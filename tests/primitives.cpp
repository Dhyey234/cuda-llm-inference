#include "nanoinfer.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using Vec = std::vector<float>;

struct Check {
    nano::Device& device;
    std::mt19937 rng{806};

    Vec random(int count) {
        std::uniform_real_distribution<float> dist(-2, 2);
        Vec values(count);
        for (float& value : values) value = dist(rng);
        return values;
    }

    nano::Buffer upload(const Vec& values) {
        auto b = device.allocate(values.size() * sizeof(float));
        device.upload(b.get(), values.data(), values.size() * sizeof(float));
        return b;
    }

    void equal(const char* name, const nano::Buffer& actual, const Vec& expected, float tolerance) {
        Vec got(expected.size());
        device.download(got.data(), actual.get(), got.size() * sizeof(float));
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i]) || std::abs(got[i] - expected[i]) > tolerance)
                throw std::runtime_error(std::string(name) + " at " + std::to_string(i) +
                    ": got " + std::to_string(got[i]) + ", expected " + std::to_string(expected[i]));
        }
    }
};

float* p(const nano::Buffer& b) { return static_cast<float*>(b.get()); }

void projections(Check& check, bool cuda) {
    for (int n : {1, 19}) {
        for (int k : {1, 31, 37, 132}) {
            constexpr int rows = 19;
            auto w = check.random(rows * k), x = check.random(n * k), bias = check.random(rows);
            std::fill_n(w.begin(), k, 0.0f);
            const auto in = check.upload(x), offsets = check.upload(bias);
            const auto result = check.device.allocate(n * rows * sizeof(float));
            const auto unpacked = check.device.allocate(w.size() * sizeof(float));
            for (auto f : {nano::Format::f32, nano::Format::f16, nano::Format::q8, nano::Format::q4}) {
                if (!cuda && f != nano::Format::f32) continue;
                const auto mat = check.device.matrix(w.data(), rows, k, f);
                check.device.unpack(p(unpacked), mat);
                Vec expected = w, restored(w.size());
                check.device.download(restored.data(), unpacked.get(), restored.size() * sizeof(float));
                for (int r = 0; r < rows; ++r) {
                    for (int start = 0; start < k; start += 32) {
                        float max_abs = 0;
                        for (int j = start; j < std::min(k, start + 32); ++j)
                            max_abs = std::max(max_abs, std::abs(w[r * k + j]));
                        const float codes = f == nano::Format::q8 ? 127 : 7;
                        const float step = max_abs / codes;
                        for (int j = start; j < std::min(k, start + 32); ++j) {
                            const int i = r * k + j;
                            if ((f == nano::Format::q8 || f == nano::Format::q4) && step > 0)
                                expected[i] = std::nearbyint(w[i] / step) * step;
                            const float tol = f == nano::Format::f16 ? 0.001f : 0.000002f;
                            if (!std::isfinite(restored[i]) || std::abs(restored[i] - expected[i]) > tol)
                                throw std::runtime_error("weight packing/dequantization mismatch");
                        }
                    }
                }
                Vec reference(n * rows);
                for (int t = 0; t < n; ++t) {
                    for (int row = 0; row < rows; ++row) {
                        double sum = bias[row];
                        for (int i = 0; i < k; ++i)
                            sum += double(x[t * k + i]) * restored[row * k + i];
                        reference[t * rows + row] = float(sum);
                    }
                }
                for (auto variant : {nano::Kernel::naive, nano::Kernel::tiled, nano::Kernel::vector_quant}) {
                    check.device.project(p(result), p(in), mat, p(offsets), n, variant);
                    float tolerance = f == nano::Format::f16 && n > 1 && variant != nano::Kernel::naive ?
                        0.025f : 0.00015f;
                    check.equal("projection", result, reference, tolerance);
                }
            }
        }
    }
}

void elementwise(Check& check) {
    constexpr int count = 259;
    const auto x = check.random(count), y = check.random(count), weights = check.random(count);
    auto in = check.upload(x), residual = check.upload(y), w = check.upload(weights);
    auto out = check.device.allocate(count * sizeof(float));
    Vec sum(count), normalized(count), activated(count);
    double sum_sq = 0, x_sq = 0;
    for (int i = 0; i < count; ++i) {
        sum[i] = x[i] + y[i];
        sum_sq += double(sum[i]) * sum[i];
        x_sq += double(x[i]) * x[i];
        activated[i] = float(double(x[i]) * y[i] / (1 + std::exp(-double(x[i]))));
    }
    for (int i = 0; i < count; ++i)
        normalized[i] = float(double(x[i]) * weights[i] / std::sqrt(x_sq / count + 1e-5));
    check.device.norm(p(out), p(in), p(w), 1, count, 1e-5f);
    check.equal("RMSNorm", out, normalized, 2e-6f);
    for (int i = 0; i < count; ++i)
        normalized[i] = float(double(sum[i]) * weights[i] / std::sqrt(sum_sq / count + 1e-5));
    check.device.norm(p(out), p(in), p(residual), p(w), 1, count, 1e-5f);
    check.equal("fused RMSNorm", out, normalized, 2e-6f);
    check.equal("fused residual", in, sum, 1e-7f);
    check.device.upload(in.get(), x.data(), count * sizeof(float));
    check.device.add(p(in), p(residual), count);
    check.equal("residual", in, sum, 1e-7f);
    check.device.upload(in.get(), x.data(), count * sizeof(float));
    check.device.swiglu(p(in), p(residual), count);
    check.equal("SwiGLU", in, activated, 1e-6f);
}

void attention(Check& check) {
    constexpr int dim = 120, heads = 6, head = 20, kv = 2, width = head * kv;
    constexpr int context = 143, batch = 4, start = 134;
    nano::Config c{dim, 128, 1, heads, kv, head, 19, context, 0, true, false, 1e-5f, 10000};
    auto queries = check.random(batch * dim), keys = check.random(batch * width), vals = check.random(batch * width);
    auto kc = check.random(context * width), vc = check.random(context * width);
    auto q = check.upload(queries), k = check.upload(keys), v = check.upload(vals);
    auto key_cache = check.upload(kc), value_cache = check.upload(vc);
    Vec f(head / 2);
    for (int i = 0; i < head / 2; ++i) f[i] = std::pow(10000.0, -2.0 * i / head);
    auto freq = check.upload(f);
    const auto rotate = [&](Vec& x, int offset, int pos) {
        const Vec before(x.begin() + offset, x.begin() + offset + head);
        for (int i = 0; i < head; ++i) {
            const double angle = double(pos) * f[i % (head / 2)];
            const float rotated = i < head / 2 ? -before[i + head / 2] : before[i - head / 2];
            x[offset + i] = float(before[i] * std::cos(angle) + rotated * std::sin(angle));
        }
    };
    for (int t = 0; t < batch; ++t) {
        std::copy_n(keys.begin() + t * width, width, kc.begin() + (start + t) * width);
        std::copy_n(vals.begin() + t * width, width, vc.begin() + (start + t) * width);
        for (int h = 0; h < heads; ++h) rotate(queries, t * dim + h * head, start + t);
        for (int h = 0; h < kv; ++h) rotate(kc, (start + t) * width + h * head, start + t);
    }
    check.device.cache(p(q), p(key_cache), p(value_cache), p(k), p(v), p(freq), c, start, batch);
    check.equal("RoPE Q", q, queries, 0.00003f);
    check.equal("RoPE K/cache offset", key_cache, kc, 0.00003f);
    check.equal("V cache offset", value_cache, vc, 0.0f);

    auto out = check.device.allocate(batch * dim * sizeof(float));
    Vec poison(batch * heads * context, std::numeric_limits<float>::quiet_NaN());
    auto scores = check.upload(poison);
    Vec expected(batch * dim);
    for (int t = 0; t < batch; ++t) {
        for (int h = 0; h < heads; ++h) {
            const int g = h / (heads / kv), base = t * dim + h * head;
            std::vector<double> weights(start + t + 1);
            double denominator = 0;
            for (int pos = 0; pos <= start + t; ++pos) {
                double dot = 0;
                for (int i = 0; i < head; ++i)
                    dot += double(queries[base + i]) * kc[pos * width + g * head + i];
                weights[pos] = std::exp(dot / std::sqrt(double(head)));
                denominator += weights[pos];
            }
            for (int i = 0; i < head; ++i) {
                double sum = 0;
                for (int pos = 0; pos <= start + t; ++pos)
                    sum += weights[pos] * vc[pos * width + g * head + i];
                expected[base + i] = float(sum / denominator);
            }
        }
    }
    for (auto variant : {nano::Attention::classic, nano::Attention::online}) {
        check.device.attend(p(out), variant == nano::Attention::classic ? p(scores) : nullptr,
                            p(q), p(key_cache), p(value_cache), c, start, batch, variant);
        check.equal("causal GQA", out, expected, 0.00003f);
    }
}

void sampling() {
    std::mt19937 rng(17);
    const Vec logits{4, 4, 2, -2};
    if (nano::sample(logits, 0, 0, 1, rng) != 0 ||
        nano::sample(logits, 1, 1, 1, rng) != 0 ||
        nano::sample(logits, 1, 0, 0.1f, rng) != 0)
        throw std::runtime_error("sampling cutoff or tie mismatch");
    for (int i = 0; i < 100; ++i)
        if (nano::sample(logits, 0.5f, 2, 0.95f, rng) > 1)
            throw std::runtime_error("top-k excluded a candidate incorrectly");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool cuda = argc > 1 && std::string(argv[1]) == "cuda";
        auto device = nano::cpu_device();
#ifdef NANOINFER_CUDA
        if (cuda) device = nano::cuda_device();
#endif
        Check check{*device};
        projections(check, cuda);
        elementwise(check);
        attention(check);
        sampling();
        auto high = check.random(1741);
        high[400] = high[1677] = 10;
        const auto values = check.upload(high);
        if (device->argmax(p(values), high.size()) != 400)
            throw std::runtime_error("device argmax failed cross-block tie");

        std::cout << "primitive regression tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
