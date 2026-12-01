#include "nanoinfer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace nano {
namespace {

class Cpu final : public Device {
    struct Usage { std::size_t current = 0, peak = 0; };
    std::shared_ptr<Usage> usage_ = std::make_shared<Usage>();

public:
    Buffer allocate(std::size_t bytes) override {
        auto* p = ::operator new(bytes);
        usage_->current += bytes;
        usage_->peak = std::max(usage_->current, usage_->peak);
        return Buffer(p, [usage = usage_, bytes](void* memory) {
            ::operator delete(memory);
            usage->current -= bytes;
        });
    }

    void upload(void* to, const void* from, std::size_t bytes) override {
        std::memcpy(to, from, bytes);
    }

    void download(void* to, const void* from, std::size_t bytes) override {
        std::memcpy(to, from, bytes);
    }

    void sync() override {}
    std::size_t allocated() const override { return usage_->current; }
    std::size_t peak() const override { return usage_->peak; }

    Matrix matrix(const float* weights, int rows, int cols, Format format) override {
        if (format != Format::f32) throw std::invalid_argument("CPU supports FP32 weights");
        // The caller's model mapping must outlive this view.
        return {Buffer(const_cast<float*>(weights), [](void*) {}), {}, rows, cols, format};
    }

    void unpack(float* out, const Matrix& mat) override {
        std::memcpy(out, mat.data.get(), std::size_t(mat.rows) * mat.cols * sizeof(float));
    }

    void embed(float* out, const Matrix& mat, const int* tokens, int batch) override {
        const auto* w = static_cast<const float*>(mat.data.get());
        for (int t = 0; t < batch; ++t)
            std::copy_n(w + std::size_t(tokens[t]) * mat.cols, mat.cols, out + t * mat.cols);
    }

    void project(float* out, const float* x, const Matrix& mat, const float* bias,
                 int batch, Kernel) override {
        const auto* w = static_cast<const float*>(mat.data.get());
        for (int t = 0; t < batch; ++t) {
            for (int r = 0; r < mat.rows; ++r) {
                const auto* row = w + std::size_t(r) * mat.cols;
                float dot = 0;
                for (int k = 0; k < mat.cols; ++k) dot += row[k] * x[t * mat.cols + k];
                out[t * mat.rows + r] = dot + (bias ? bias[r] : 0);
            }
        }
    }

    void norm(float* out, const float* x, const float* w, int batch, int dim,
              float epsilon) override {
        for (int t = 0; t < batch; ++t) {
            const int offset = t * dim;
            float ss = 0;
            for (int i = 0; i < dim; ++i) ss += x[offset + i] * x[offset + i];
            const float scale = 1 / std::sqrt(ss / dim + epsilon);
            for (int i = 0; i < dim; ++i) out[offset + i] = x[offset + i] * scale * w[i];
        }
    }

    void norm(float* out, float* x, const float* residual, const float* w, int batch,
              int dim, float epsilon) override {
        add(x, residual, batch * dim);
        norm(out, x, w, batch, dim, epsilon);
    }

    void cache(float* q, float* keys, float* values, const float* k, const float* v,
               const float* frequencies, const Config& c, int start, int batch) override {
        const auto rotate = [&](float* out, const float* in, int position) {
            for (int i = 0; i < c.head_dim / 2; ++i) {
                const int j = i + c.head_dim / 2;
                const float angle = position * frequencies[i];
                const float cosine = std::cos(angle), sine = std::sin(angle);
                const float a = in[i], b = in[j];
                out[i] = a * cosine - b * sine;
                out[j] = b * cosine + a * sine;
            }
        };
        for (int t = 0; t < batch; ++t) {
            const auto offset = std::size_t(start + t) * c.kv_dim();
            for (int h = 0; h < c.heads; ++h) {
                auto* query = q + t * c.dim + h * c.head_dim;
                rotate(query, query, start + t);
            }
            for (int h = 0; h < c.kv_heads; ++h) {
                const int head_offset = h * c.head_dim;
                rotate(keys + offset + head_offset, k + t * c.kv_dim() + head_offset, start + t);
            }
            std::copy_n(v + t * c.kv_dim(), c.kv_dim(), values + offset);
        }
    }

    void attend(float* out, float* scores, const float* q, const float* keys,
                const float* values, const Config& c, int start, int batch,
                Attention variant) override {
        const float scale = 1 / std::sqrt(float(c.head_dim));
        const int stride = start + batch;
        std::vector<float> temporary(variant == Attention::online ? stride : 0);
        for (int t = 0; t < batch; ++t) {
            const int limit = start + t + 1;
            for (int h = 0; h < c.heads; ++h) {
                const int q_offset = t * c.dim + h * c.head_dim;
                const int kv_offset = h / (c.heads / c.kv_heads) * c.head_dim;
                float* p = scores ? scores + std::size_t(t * c.heads + h) * stride : temporary.data();
                for (int pos = 0; pos < limit; ++pos) {
                    const auto* key = keys + std::size_t(pos) * c.kv_dim() + kv_offset;
                    float dot = 0;
                    for (int i = 0; i < c.head_dim; ++i) dot += key[i] * q[q_offset + i];
                    p[pos] = dot * scale;
                }
                const float max_score = *std::max_element(p, p + limit);
                float sum = 0;
                for (int pos = 0; pos < limit; ++pos) {
                    p[pos] = std::exp(p[pos] - max_score);
                    sum += p[pos];
                }
                auto* result = out + q_offset;
                std::fill_n(result, c.head_dim, 0.0f);
                for (int pos = 0; pos < limit; ++pos) {
                    p[pos] /= sum;
                    const auto* value = values + std::size_t(pos) * c.kv_dim() + kv_offset;
                    for (int i = 0; i < c.head_dim; ++i) result[i] += p[pos] * value[i];
                }
            }
        }
    }

    void swiglu(float* gate, const float* up, int count) override {
        for (int i = 0; i < count; ++i)
            gate[i] = (gate[i] / (1 + std::exp(-gate[i]))) * up[i];
    }

    int argmax(const float* logits, int count) override {
        return int(std::max_element(logits, logits + count) - logits);
    }

    void add(float* x, const float* residual, int count) override {
        for (int i = 0; i < count; ++i) x[i] += residual[i];
    }
};

}  // namespace

std::unique_ptr<Device> cpu_device() { return std::make_unique<Cpu>(); }

}  // namespace nano
