#include "nanoinfer_cuda.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}

struct Event {
    cudaEvent_t handle{};
    Event() { check(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
};

struct Blas {
    cublasHandle_t handle{};
    explicit Blas(cudaStream_t stream) {
        check(cublasCreate(&handle));
        check(cublasSetStream(handle, stream));
        check(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    }
    ~Blas() { cublasDestroy(handle); }
};

template<class Fn>
void measure(const char* name, int m, int n, int k, double flops, double bytes,
             cudaStream_t stream, const Fn& fn, int iterations = 30) {
    constexpr int samples = 11;
    Event start, stop;
    for (int i = 0; i < 10; ++i) fn();
    check(cudaStreamSynchronize(stream));
    std::vector<float> durations;
    for (int j = 0; j < samples; ++j) {
        check(cudaEventRecord(start.handle, stream));
        for (int i = 0; i < iterations; ++i) fn();
        check(cudaEventRecord(stop.handle, stream));
        check(cudaEventSynchronize(stop.handle));
        float ms;
        check(cudaEventElapsedTime(&ms, start.handle, stop.handle));
        durations.push_back(ms / iterations);
    }
    std::sort(durations.begin(), durations.end());
    const double ms = durations[samples / 2];
    std::cout << name << ',' << m << ',' << n << ',' << k << ',' << ms * 1000 << ','
              << durations[10] * 1000 << ',' << flops / (ms * 1e9) << ','
              << bytes / (ms * 1e6) << ',' << samples << ',' << iterations << '\n';
}

float* ptr(const nano::Buffer& b) { return static_cast<float*>(b.get()); }

void projections(nano::Device& d, Blas& blas, int m, int n, int k, std::mt19937& rng) {
    const auto stream = nano::cuda_stream(d);
    std::uniform_real_distribution<float> uniform(-0.5f, 0.5f);
    std::vector<float> w(std::size_t(n) * k), x(std::size_t(m) * k);
    for (float& v : w) v = uniform(rng);
    for (float& v : x) v = uniform(rng);
    const auto input = d.allocate(x.size() * sizeof(float));
    const auto output = d.allocate(std::size_t(m) * n * sizeof(float));
    d.upload(input.get(), x.data(), x.size() * sizeof(float));
    const double flops = 2.0 * m * n * k;
    for (auto format : {nano::Format::f32, nano::Format::f16, nano::Format::q8, nano::Format::q4}) {
        const auto mat = d.matrix(w.data(), n, k, format);
        const double bytes = x.size() * sizeof(float) + double(m) * n * sizeof(float) +
            (format == nano::Format::f32 ? w.size() * 4.0 :
             format == nano::Format::f16 ? w.size() * 2.0 :
             n * double((k + 31) / 32) * (format == nano::Format::q8 ? 36 : 20));
        if (format == nano::Format::f32) {
            measure("naive_f32", m, n, k, flops, bytes, stream, [&] {
                d.project(ptr(output), ptr(input), mat, nullptr, m, nano::Kernel::naive);
            });
            const float alpha = 1, beta = 0;
            measure("cublas_f32", m, n, k, flops, bytes, stream, [&] {
                check(cublasSgemm(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                                  &alpha, ptr(mat.data), k, ptr(input), k, &beta, ptr(output), n));
            });
        }
        const char* label = format == nano::Format::f32 ? "optimized_f32" :
                            format == nano::Format::f16 ? "optimized_f16" :
                            format == nano::Format::q8 ? "optimized_q8" : "optimized_q4";
        measure(label, m, n, k, flops, bytes, stream, [&] {
            d.project(ptr(output), ptr(input), mat, nullptr, m, nano::Kernel::tiled);
        });
        if (m == 1 && (format == nano::Format::q8 || format == nano::Format::q4)) {
            measure(format == nano::Format::q8 ? "vector_q8" : "vector_q4",
                    m, n, k, flops, bytes, stream, [&] {
                d.project(ptr(output), ptr(input), mat, nullptr, m, nano::Kernel::vector_quant);
            });
        }
    }
}

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    ~Graph() {
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
    }
};

void launches(nano::Device& d, cudaStream_t stream, float* x, const float* y) {
    constexpr int nodes = 128, width = 896;
    const auto submit = [&] {
        for (int i = 0; i < nodes; ++i) d.add(x, y, width);
    };
    Graph g;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    submit();
    check(cudaStreamEndCapture(stream, &g.graph));
    check(cudaGraphInstantiate(&g.executable, g.graph, 0));
    measure("eager_128_launches", nodes, width, 0, 0, 0, stream, submit, 10);
    measure("graph_128_nodes", nodes, width, 0, 0, 0, stream, [&] {
        check(cudaGraphLaunch(g.executable, stream));
    }, 10);
}

void primitives(nano::Device& d) {
    const auto stream = nano::cuda_stream(d);
    constexpr int dim = 896, batch = 32, length = 512;
    nano::Config c{dim, 4864, 1, 14, 2, 64, 0, length, 0, true, true, 1e-6f, 1e6f};
    const auto make = [&](std::size_t count) {
        auto b = d.allocate(count * sizeof(float));
        check(cudaMemsetAsync(b.get(), 0, count * sizeof(float), stream));
        return b;
    };
    auto x = make(batch * dim), y = make(batch * dim), w = make(dim);
    auto q = make(batch * dim), k = make(batch * c.kv_dim()), v = make(batch * c.kv_dim());
    auto keys = make(length * c.kv_dim()), values = make(length * c.kv_dim());
    auto scores = make(batch * c.heads * length), freq = make(c.head_dim / 2);
    measure("rmsnorm", batch, dim, 0, 0, 0, stream, [&] {
        d.norm(ptr(y), ptr(x), ptr(w), batch, dim, c.epsilon);
    });
    measure("residual_rmsnorm", batch, dim, 0, 0, 0, stream, [&] {
        d.norm(ptr(y), ptr(x), ptr(q), ptr(w), batch, dim, c.epsilon);
    });
    measure("residual", batch, dim, 0, 0, 0, stream, [&] { d.add(ptr(x), ptr(y), batch * dim); });
    measure("swiglu", batch, dim, 0, 0, 0, stream, [&] { d.swiglu(ptr(x), ptr(y), batch * dim); });
    measure("rope_and_cache", batch, dim, length, 0, 0, stream, [&] {
        d.cache(ptr(q), ptr(keys), ptr(values), ptr(k), ptr(v), ptr(freq), c, length - batch, batch);
    });
    measure("attention_classic", batch, dim, length, 0, 0, stream, [&] {
        d.attend(ptr(y), ptr(scores), ptr(q), ptr(keys), ptr(values), c, length - batch, batch, nano::Attention::classic);
    });
    measure("attention_online", batch, dim, length, 0, 0, stream, [&] {
        d.attend(ptr(y), nullptr, ptr(q), ptr(keys), ptr(values), c, length - batch, batch, nano::Attention::online);
    });
    const std::vector<float> weights(batch * dim, 0.125f);
    const auto mat = d.matrix(weights.data(), batch, dim, nano::Format::q4);
    measure("dequant_q4", batch, dim, 0, 0, 0, stream, [&] { d.unpack(ptr(y), mat); });
    launches(d, stream, ptr(x), ptr(y));
    // Keep these allocations much larger than L2 for a DRAM-level copy ceiling.
    const std::size_t count = 32 * 1024 * 1024;
    auto source = make(count), destination = make(count);
    measure("device_copy", 1, int(count), 0, 0, 2.0 * count * sizeof(float), stream, [&] {
        check(cudaMemcpyAsync(destination.get(), source.get(), count * sizeof(float),
                             cudaMemcpyDeviceToDevice, stream));
    });
}

}  // namespace

int main() {
    try {
        auto device = nano::cuda_device();
        Blas blas(nano::cuda_stream(*device));
        std::mt19937 rng(1505);
        std::cout << "kernel,m,n,k,median_us,p95_us,tflops,effective_gb_s,samples,iterations_per_sample\n"
                  << std::setprecision(8);
        projections(*device, blas, 32, 896, 896, rng);
        projections(*device, blas, 128, 2048, 1024, rng);
        projections(*device, blas, 1, 151936, 896, rng);
        primitives(*device);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
