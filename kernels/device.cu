#include "nanoinfer_cuda.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace nano {
namespace {

constexpr int warp = 32;
constexpr int threads = 128;
constexpr int tile = 16;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int ceil_div(int size, int divisor) { return (size + divisor - 1) / divisor; }

__device__ float warp_sum(float value) {
    for (int distance = warp / 2; distance; distance /= 2)
        value += __shfl_down_sync(0xffffffff, value, distance);
    return value;
}

__device__ float warp_max(float value) {
    for (int distance = warp / 2; distance; distance /= 2)
        value = fmaxf(value, __shfl_down_sync(0xffffffff, value, distance));
    return value;
}

template<bool max_reduce>
__device__ float block_reduce(float value) {
    __shared__ float partial[threads / warp];
    __shared__ float result;
    const int lane = threadIdx.x % warp;
    const int group = threadIdx.x / warp;
    const float reduced = max_reduce ? warp_max(value) : warp_sum(value);
    if (lane == 0) partial[group] = reduced;
    __syncthreads();
    if (group == 0) {
        const float identity = max_reduce ? -CUDART_INF_F : 0.0f;
        const float local = lane < threads / warp ? partial[lane] : identity;
        const float total = max_reduce ? warp_max(local) : warp_sum(local);
        if (lane == 0) result = total;
    }
    __syncthreads();
    const float total = result;
    // All threads must read result before a subsequent reduction can overwrite it.
    __syncthreads();
    return total;
}

struct Weights {
    const void* data;
    const float* scales;
    int rows, cols, groups;
};

template<Format format>
__device__ float weight(Weights w, int row, int col) {
    if constexpr (format == Format::f32)
        return static_cast<const float*>(w.data)[std::size_t(row) * w.cols + col];
    if constexpr (format == Format::f16)
        return __half2float(static_cast<const __half*>(w.data)[std::size_t(row) * w.cols + col]);

    const auto group = std::size_t(row) * w.groups + col / warp;
    const auto lane = col % warp;
    if constexpr (format == Format::q8)
        return static_cast<const signed char*>(w.data)[group * warp + lane] * w.scales[group];
    const auto packed = static_cast<const unsigned char*>(w.data)[group * (warp / 2) + lane / 2];
    return (int((packed >> (4 * (lane % 2))) & 15) - 8) * w.scales[group];
}

__global__ void to_half(__half* out, const float* input, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2half_rn(input[i]);
}

template<bool int4>
__global__ void pack(void* out, float* scales, const float* input, int cols, int groups, int total) {
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (group >= total) return;
    const int lane = threadIdx.x % warp;
    const int col = (group % groups) * warp + lane;
    const float value = col < cols ? input[std::size_t(group / groups) * cols + col] : 0.0f;
    constexpr int max_code = int4 ? 7 : 127;
    const float maximum = __shfl_sync(0xffffffff, warp_max(fabsf(value)), 0);
    const float scale = maximum > 0 ? maximum / max_code : 1.0f;
    if (lane == 0) scales[group] = scale;
    const int quantized = max(-max_code, min(max_code, __float2int_rn(value / scale)));
    if constexpr (int4) {
        const int neighbor = __shfl_xor_sync(0xffffffff, quantized, 1);
        if (lane % 2 == 0)
            static_cast<unsigned char*>(out)[std::size_t(group) * 16 + lane / 2] =
                (quantized + 8) | ((neighbor + 8) << 4);
    } else {
        static_cast<signed char*>(out)[std::size_t(group) * 32 + lane] = quantized;
    }
}

template<Format format>
__global__ void gather(float* out, Weights w, const int* tokens, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * w.cols) {
        const int row = i / w.cols;
        out[i] = weight<format>(w, tokens ? tokens[row] : row, i % w.cols);
    }
}

template<Format format>
__global__ void naive_project(float* out, const float* x, Weights w, const float* bias, int batch) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch * w.rows) return;
    const int row = index % w.rows;
    const float* activation = x + (index / w.rows) * w.cols;
    float sum = 0.0f;
    for (int i = 0; i < w.cols; ++i) sum = fmaf(activation[i], weight<format>(w, row, i), sum);
    out[index] = sum + (bias ? bias[row] : 0.0f);
}

template<Format format>
__global__ void matvec(float* out, const float* x, Weights w, const float* bias) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row >= w.rows) return;
    const int lane = threadIdx.x % warp;
    float sum = 0.0f;
    if constexpr (format == Format::f32) {
        if (w.cols % 4 == 0) {
            const auto* weights = reinterpret_cast<const float4*>(static_cast<const float*>(w.data)
                                  + std::size_t(row) * w.cols);
            const auto* activation = reinterpret_cast<const float4*>(x);
            for (int i = lane; i < w.cols / 4; i += warp) {
                const float4 a = activation[i], b = weights[i];
                sum = fmaf(a.x, b.x, sum);
                sum = fmaf(a.y, b.y, sum);
                sum = fmaf(a.z, b.z, sum);
                sum = fmaf(a.w, b.w, sum);
            }
        } else {
            for (int i = lane; i < w.cols; i += warp) sum = fmaf(x[i], weight<format>(w, row, i), sum);
        }
    } else {
        for (int i = lane; i < w.cols; i += warp) sum = fmaf(x[i], weight<format>(w, row, i), sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) out[row] = sum + (bias ? bias[row] : 0.0f);
}

template<bool int4>
__global__ void quant_matvec(float* out, const float* x, Weights w, const float* bias) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (row >= w.rows) return;
    const int lane = threadIdx.x % warp;
    float sum = 0.0f;
    const auto* input = reinterpret_cast<const float4*>(x);
    const std::size_t row_start = std::size_t(row) * w.groups * (warp / 4);
    for (int vector = lane; vector < w.cols / 4; vector += warp) {
        const std::size_t index = row_start + vector;
        const float4 a = input[vector];
        float code_dot;
        if constexpr (int4) {
            const unsigned packed = static_cast<const unsigned short*>(w.data)[index];
            code_dot = a.x * (int(packed & 15) - 8);
            code_dot = fmaf(a.y, int((packed >> 4) & 15) - 8, code_dot);
            code_dot = fmaf(a.z, int((packed >> 8) & 15) - 8, code_dot);
            code_dot = fmaf(a.w, int(packed >> 12) - 8, code_dot);
        } else {
            const char4 codes = static_cast<const char4*>(w.data)[index];
            code_dot = a.x * codes.x;
            code_dot = fmaf(a.y, codes.y, code_dot);
            code_dot = fmaf(a.z, codes.z, code_dot);
            code_dot = fmaf(a.w, codes.w, code_dot);
        }
        sum = fmaf(code_dot, w.scales[index / (warp / 4)], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) out[row] = sum + (bias ? bias[row] : 0.0f);
}

template<Format format>
__global__ void tiled_project(float* out, const float* x, Weights w, const float* bias, int batch) {
    __shared__ float a[tile][tile];
    __shared__ float b[tile][tile + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int token = blockIdx.y * tile + ty;
    const int row = blockIdx.x * tile + tx;
    const int weight_row = blockIdx.x * tile + ty;
    float sum = 0.0f;
    for (int k = 0; k < w.cols; k += tile) {
        const int col = k + tx;
        a[ty][tx] = token < batch && col < w.cols ? x[token * w.cols + col] : 0.0f;
        b[tx][ty] = weight_row < w.rows && col < w.cols ? weight<format>(w, weight_row, col) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < tile; ++i) sum = fmaf(a[ty][i], b[i][tx], sum);
        __syncthreads();
    }
    if (token < batch && row < w.rows) out[token * w.rows + row] = sum + (bias ? bias[row] : 0.0f);
}

__global__ void tensor_project(float* out, const float* x, Weights w, const float* bias, int batch) {
    using namespace nvcuda::wmma;
    __shared__ __align__(32) __half a[tile * tile], b[tile * tile];
    __shared__ __align__(32) float result[tile * tile];
    fragment<accumulator, tile, tile, tile, float> acc;
    fill_fragment(acc, 0.0f);
    for (int k = 0; k < w.cols; k += tile) {
        for (int i = threadIdx.x; i < tile * tile; i += warp) {
            const int col = k + i % tile;
            const int token = blockIdx.y * tile + i / tile;
            const int row = blockIdx.x * tile + i / tile;
            a[i] = __float2half_rn(token < batch && col < w.cols ? x[token * w.cols + col] : 0.0f);
            b[i] = row < w.rows && col < w.cols ?
                static_cast<const __half*>(w.data)[std::size_t(row) * w.cols + col] : __float2half(0);
        }
        __syncwarp();
        fragment<matrix_a, tile, tile, tile, __half, row_major> lhs;
        fragment<matrix_b, tile, tile, tile, __half, col_major> rhs;
        load_matrix_sync(lhs, a, tile);
        load_matrix_sync(rhs, b, tile);
        mma_sync(acc, lhs, rhs, acc);
        __syncwarp();
    }
    store_matrix_sync(result, acc, tile, mem_row_major);
    __syncwarp();
    for (int i = threadIdx.x; i < tile * tile; i += warp) {
        const int token = blockIdx.y * tile + i / tile;
        const int row = blockIdx.x * tile + i % tile;
        if (token < batch && row < w.rows) out[token * w.rows + row] = result[i] + (bias ? bias[row] : 0.0f);
    }
}

template<bool fused>
__global__ void rms(float* out, const float* x, float* updated, const float* residual,
                    const float* weights, int dim, float epsilon) {
    const int offset = blockIdx.x * dim;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float value = x[offset + i];
        if constexpr (fused) {
            value += residual[offset + i];
            updated[offset + i] = value;
        }
        sum = fmaf(value, value, sum);
    }
    const float scale = rsqrtf(block_reduce<false>(sum) / dim + epsilon);
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        out[offset + i] = x[offset + i] * scale * weights[i];
}

__global__ void rotate_and_cache(float* q, float* keys, float* values, const float* k, const float* v,
                                 const float* frequencies, Config c, int start, int batch) {
    const int half = c.head_dim / 2;
    const int per_token = (c.heads + c.kv_heads) * half;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch * per_token) return;
    const int t = index / per_token, h = index % per_token / half, i = index % half;
    float sine, cosine;
    sincosf((start + t) * frequencies[i], &sine, &cosine);
    const float* input;
    float* output;
    if (h < c.heads) {
        output = q + t * c.dim + h * c.head_dim;
        input = output;
    } else {
        const int head = (h - c.heads) * c.head_dim;
        const int src = t * c.kv_heads * c.head_dim + head;
        const auto dst = std::size_t(start + t) * c.kv_heads * c.head_dim + head;
        input = k + src;
        output = keys + dst;
        values[dst + i] = v[src + i];
        values[dst + i + half] = v[src + i + half];
    }
    const float a = input[i], b = input[i + half];
    output[i] = a * cosine - b * sine;
    output[i + half] = b * cosine + a * sine;
}

__global__ void attention_scores(float* scores, const float* q, const float* keys, Config c,
                                 int start, int stride) {
    const int pos = (blockIdx.x * blockDim.x + threadIdx.x) / warp;
    if (pos >= stride) return;
    const int t = blockIdx.y / c.heads, h = blockIdx.y % c.heads;
    if (pos > start + t) return;
    const int kv_head = h / (c.heads / c.kv_heads);
    const auto* key = keys + (std::size_t(pos) * c.kv_heads + kv_head) * c.head_dim;
    const auto* query = q + blockIdx.y * c.head_dim;
    float sum = 0.0f;
    for (int i = threadIdx.x % warp; i < c.head_dim; i += warp) sum = fmaf(query[i], key[i], sum);
    sum = warp_sum(sum);
    if (threadIdx.x % warp == 0)
        scores[std::size_t(blockIdx.y) * stride + pos] = sum * rsqrtf(float(c.head_dim));
}

__global__ void causal_softmax(float* scores, int heads, int start, int stride) {
    const int limit = start + blockIdx.x / heads + 1;
    auto* row = scores + std::size_t(blockIdx.x) * stride;
    float highest = -CUDART_INF_F;
    for (int i = threadIdx.x; i < limit; i += blockDim.x) highest = fmaxf(highest, row[i]);
    highest = block_reduce<true>(highest);
    float total = 0.0f;
    for (int i = threadIdx.x; i < limit; i += blockDim.x) {
        row[i] = expf(row[i] - highest);
        total += row[i];
    }
    const float inverse = 1.0f / block_reduce<false>(total);
    for (int i = threadIdx.x; i < limit; i += blockDim.x) row[i] *= inverse;
}

__global__ void attention_values(float* out, const float* scores, const float* values, Config c,
                                 int start, int stride) {
    const int limit = start + blockIdx.x / c.heads + 1;
    const int head = (blockIdx.x % c.heads) / (c.heads / c.kv_heads);
    const auto* p = scores + std::size_t(blockIdx.x) * stride;
    for (int i = threadIdx.x; i < c.head_dim; i += blockDim.x) {
        float sum = 0.0f;
        for (int pos = 0; pos < limit; ++pos)
            sum = fmaf(p[pos], values[(std::size_t(pos) * c.kv_heads + head) * c.head_dim + i], sum);
        out[blockIdx.x * c.head_dim + i] = sum;
    }
}

__global__ void attention_online(float* out, const float* q, const float* keys, const float* values,
                                 Config c, int start) {
    constexpr int time_tile = threads / warp;
    __shared__ float p[time_tile], carry, denominator;
    const int group = threadIdx.x / warp, lane = threadIdx.x % warp;
    const int limit = start + blockIdx.x / c.heads + 1;
    const int head = (blockIdx.x % c.heads) / (c.heads / c.kv_heads);
    const float* query = q + blockIdx.x * c.head_dim;
    const int channel = threadIdx.x;
    const int second = channel + threads;
    float high = -CUDART_INF_F, numerator = 0.0f, numerator_second = 0.0f;
    if (channel == 0) denominator = 0.0f;
    for (int base = 0; base < limit; base += time_tile) {
        const int pos = base + group;
        float dot = 0.0f;
        if (pos < limit) {
            const auto* key = keys + (std::size_t(pos) * c.kv_heads + head) * c.head_dim;
            for (int i = lane; i < c.head_dim; i += warp) dot = fmaf(query[i], key[i], dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) p[group] = pos < limit ? dot * rsqrtf(float(c.head_dim)) : -CUDART_INF_F;
        __syncthreads();
        if (channel == 0) {
            float next = high;
            for (int j = 0; j < time_tile; ++j) next = fmaxf(next, p[j]);
            carry = expf(high - next);
            high = next;
            float mass = 0.0f;
            for (int j = 0; j < time_tile; ++j) {
                p[j] = expf(p[j] - high);
                mass += p[j];
            }
            denominator = denominator * carry + mass;
        }
        __syncthreads();
        numerator *= carry;
        numerator_second *= carry;
        for (int j = 0; j < time_tile && base + j < limit; ++j) {
            const auto* value = values + (std::size_t(base + j) * c.kv_heads + head) * c.head_dim;
            if (channel < c.head_dim) numerator = fmaf(p[j], value[channel], numerator);
            if (second < c.head_dim) numerator_second = fmaf(p[j], value[second], numerator_second);
        }
        __syncthreads();
    }
    if (channel < c.head_dim) out[blockIdx.x * c.head_dim + channel] = numerator / denominator;
    if (second < c.head_dim) out[blockIdx.x * c.head_dim + second] = numerator_second / denominator;
}

template<bool activation>
__global__ void elementwise(float* x, const float* other, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if constexpr (activation) x[i] = (x[i] / (1.0f + expf(-x[i]))) * other[i];
    else x[i] += other[i];
}

struct Candidate { float value; int id; };
constexpr int argmax_blocks = 256;

__device__ Candidate best(Candidate a, Candidate b) {
    return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}

template<bool final>
__global__ void reduce_argmax(const float* logits, Candidate* partial, int* result, int count) {
    __shared__ Candidate winners[threads / warp];
    Candidate local{-CUDART_INF_F, INT_MAX};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        Candidate item;
        if constexpr (final) item = partial[i];
        else item = {logits[i], i};
        local = best(local, item);
    }
    for (int lane = warp / 2; lane > 0; lane /= 2)
        local = best(local, {__shfl_down_sync(0xffffffff, local.value, lane),
                             __shfl_down_sync(0xffffffff, local.id, lane)});
    if (threadIdx.x % warp == 0) winners[threadIdx.x / warp] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < threads / warp; ++i) local = best(local, winners[i]);
        if constexpr (final) *result = local.id;
        else partial[blockIdx.x] = local;
    }
}

Weights view(const Matrix& m) {
    return {m.data.get(), static_cast<const float*>(m.scales.get()), m.rows, m.cols, ceil_div(m.cols, warp)};
}

template<class Op>
void dispatch(Format format, const Op& op) {
    switch (format) {
        case Format::f32: op(std::integral_constant<Format, Format::f32>{}); break;
        case Format::f16: op(std::integral_constant<Format, Format::f16>{}); break;
        case Format::q8: op(std::integral_constant<Format, Format::q8>{}); break;
        case Format::q4: op(std::integral_constant<Format, Format::q4>{}); break;
    }
}

class Cuda final : public Device {
    struct Usage { std::size_t current = 0, peak = 0; };
    std::shared_ptr<Usage> usage_ = std::make_shared<Usage>();
    cudaStream_t stream_{};
    Buffer argmax_scratch_, argmax_token_;

public:
    Cuda() { check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
    ~Cuda() override { cudaStreamDestroy(stream_); }

    Buffer allocate(std::size_t bytes) override {
        void* p;
        check(cudaMalloc(&p, bytes));
        usage_->current += bytes;
        usage_->peak = std::max(usage_->current, usage_->peak);
        return Buffer(p, [usage = usage_, bytes](void* memory) {
            cudaFree(memory);
            usage->current -= bytes;
        });
    }

    void upload(void* to, const void* from, std::size_t bytes) override {
        check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream_));
        // The public host-buffer API allows the source to be released on return.
        sync();
    }

    void download(void* to, const void* from, std::size_t bytes) override {
        check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, stream_));
        sync();
    }

    cudaStream_t stream() const { return stream_; }

    void sync() override { check(cudaStreamSynchronize(stream_)); }
    std::size_t allocated() const override { return usage_->current; }
    std::size_t peak() const override { return usage_->peak; }

    Matrix matrix(const float* weights, int rows, int cols, Format format) override {
        const auto elements = std::size_t(rows) * cols;
        const int groups = ceil_div(cols, warp);
        const std::size_t quant_stride = groups * (format == Format::q4 ? 16 : 32);
        if (format == Format::f32) {
            Matrix m{allocate(elements * sizeof(float)), {}, rows, cols, format};
            upload(m.data.get(), weights, elements * sizeof(float));
            return m;
        }

        const bool half = format == Format::f16;
        const auto stride = half ? std::size_t(cols) * sizeof(__half) : quant_stride;
        Matrix m{allocate(rows * stride), {}, rows, cols, format};
        if (!half) m.scales = allocate(std::size_t(rows) * groups * sizeof(float));
        const int staging_rows = std::min(rows, std::max(1, (16 * 1024 * 1024) / int(cols * sizeof(float))));
        const auto staging = allocate(std::size_t(staging_rows) * cols * sizeof(float));
        const auto* input = static_cast<const float*>(staging.get());
        for (int row = 0; row < rows; row += staging_rows) {
            const int count = std::min(rows - row, staging_rows);
            upload(staging.get(), weights + std::size_t(row) * cols, count * cols * sizeof(float));
            auto* out = static_cast<char*>(m.data.get()) + std::size_t(row) * stride;
            if (half) {
                to_half<<<ceil_div(count * cols, threads), threads, 0, stream_>>>(
                    reinterpret_cast<__half*>(out), input, count * cols);
            } else {
                auto* scales = static_cast<float*>(m.scales.get()) + std::size_t(row) * groups;
                const int total = count * groups;
                const int blocks = ceil_div(total, threads / warp);
                if (format == Format::q4)
                    pack<true><<<blocks, threads, 0, stream_>>>(out, scales, input, cols, groups, total);
                else
                    pack<false><<<blocks, threads, 0, stream_>>>(out, scales, input, cols, groups, total);
            }
            check(cudaGetLastError());
        }
        sync();
        return m;
    }

    void unpack(float* out, const Matrix& mat) override { embed(out, mat, nullptr, mat.rows); }

    void embed(float* out, const Matrix& mat, const int* tokens, int batch) override {
        const auto weights = view(mat);
        dispatch(mat.format, [&](auto f) {
            gather<decltype(f)::value><<<ceil_div(batch * mat.cols, threads), threads, 0, stream_>>>(
                out, weights, tokens, batch);
        });
        check(cudaGetLastError());
    }

    void project(float* out, const float* x, const Matrix& mat, const float* bias,
                 int batch, Kernel kernel) override {
        const auto weights = view(mat);
        const dim3 grid(ceil_div(mat.rows, tile), ceil_div(batch, tile));
        dispatch(mat.format, [&](auto f) {
            constexpr Format format = decltype(f)::value;
            if (kernel == Kernel::naive) {
                naive_project<format><<<ceil_div(batch * mat.rows, threads), threads, 0, stream_>>>(
                    out, x, weights, bias, batch);
            } else if (batch == 1) {
                const int blocks = ceil_div(mat.rows, threads / warp);
                if (kernel == Kernel::vector_quant && mat.cols % 4 == 0 &&
                    (format == Format::q4 || format == Format::q8)) {
                    quant_matvec<format == Format::q4><<<blocks, threads, 0, stream_>>>(
                        out, x, weights, bias);
                } else {
                    matvec<format><<<blocks, threads, 0, stream_>>>(out, x, weights, bias);
                }
            } else if (format == Format::f16) {
                tensor_project<<<grid, warp, 0, stream_>>>(out, x, weights, bias, batch);
            } else {
                tiled_project<format><<<grid, dim3(tile, tile), 0, stream_>>>(out, x, weights, bias, batch);
            }
        });
        check(cudaGetLastError());
    }

    void norm(float* out, const float* x, const float* w, int batch, int dim, float eps) override {
        rms<false><<<batch, threads, 0, stream_>>>(out, x, nullptr, nullptr, w, dim, eps);
        check(cudaGetLastError());
    }

    void norm(float* out, float* x, const float* residual, const float* w,
              int batch, int dim, float eps) override {
        rms<true><<<batch, threads, 0, stream_>>>(out, x, x, residual, w, dim, eps);
        check(cudaGetLastError());
    }

    void cache(float* q, float* keys, float* values, const float* k, const float* v,
               const float* frequencies, const Config& c, int start, int batch) override {
        const int count = batch * (c.heads + c.kv_heads) * (c.head_dim / 2);
        rotate_and_cache<<<ceil_div(count, threads), threads, 0, stream_>>>(
            q, keys, values, k, v, frequencies, c, start, batch);
        check(cudaGetLastError());
    }

    void attend(float* out, float* scores, const float* q, const float* keys,
                const float* values, const Config& c, int start, int batch, Attention variant) override {
        const int rows = batch * c.heads;
        if (variant == Attention::online) {
            attention_online<<<rows, threads, 0, stream_>>>(out, q, keys, values, c, start);
            check(cudaGetLastError());
            return;
        }
        const int stride = start + batch;
        attention_scores<<<dim3(ceil_div(stride, threads / warp), rows), threads, 0, stream_>>>(
            scores, q, keys, c, start, stride);
        check(cudaGetLastError());
        causal_softmax<<<rows, threads, 0, stream_>>>(scores, c.heads, start, stride);
        check(cudaGetLastError());
        attention_values<<<rows, threads, 0, stream_>>>(out, scores, values, c, start, stride);
        check(cudaGetLastError());
    }

    void swiglu(float* gate, const float* up, int count) override {
        elementwise<true><<<ceil_div(count, threads), threads, 0, stream_>>>(gate, up, count);
        check(cudaGetLastError());
    }

    int argmax(const float* logits, int count) override {
        if (!argmax_scratch_) {
            argmax_scratch_ = allocate(argmax_blocks * sizeof(Candidate));
            argmax_token_ = allocate(sizeof(int));
        }
        const int blocks = std::min(argmax_blocks, ceil_div(count, 4 * threads));
        auto* partial = static_cast<Candidate*>(argmax_scratch_.get());
        auto* result = static_cast<int*>(argmax_token_.get());
        reduce_argmax<false><<<blocks, threads, 0, stream_>>>(logits, partial, result, count);
        check(cudaGetLastError());
        reduce_argmax<true><<<1, threads, 0, stream_>>>(nullptr, partial, result, blocks);
        check(cudaGetLastError());
        int token;
        download(&token, result, sizeof(token));
        return token;
    }

    void add(float* x, const float* residual, int count) override {
        elementwise<false><<<ceil_div(count, threads), threads, 0, stream_>>>(x, residual, count);
        check(cudaGetLastError());
    }
};

}  // namespace

std::unique_ptr<Device> cuda_device() { return std::make_unique<Cuda>(); }

cudaStream_t cuda_stream(Device& device) { return dynamic_cast<Cuda&>(device).stream(); }

}  // namespace nano
