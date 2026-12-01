#include "nanoinfer.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace nano {
namespace {

float* ptr(const Buffer& buffer) { return static_cast<float*>(buffer.get()); }

struct Layer {
    Matrix q, k, v, o, gate, up, down;
    Buffer attention_norm, qb, kb, vb, ffn_norm;
};

}  // namespace

struct Engine::State {
    Device& device;
    const Config config;
    const int context, chunk;
    const Kernel kernel;
    const Attention attention;
    Matrix embedding, output;
    std::vector<Layer> layers;
    Buffer norm, k_cache, v_cache, frequencies;
    Buffer tokens, x, h, q, k, v, attended, residual, gate, up, scores, device_logits;
    std::vector<float> logits;

    Buffer floats(std::size_t count) { return device.allocate(count * sizeof(float)); }

    Buffer copy(const float* data, int count) {
        if (!data) return {};
        auto result = floats(count);
        device.upload(result.get(), data, count * sizeof(float));
        return result;
    }

    State(Device& d, const Model& m, int ctx, int batch, Format format, Kernel kp, Attention ap)
        : device(d), config(m.config), context(ctx), chunk(batch), kernel(kp), attention(ap) {
        const auto& c = config;
        embedding = d.matrix(m.embedding, c.vocab, c.dim, format);
        output = c.tied ? embedding : d.matrix(m.output, c.vocab, c.dim, format);
        for (const auto& l : m.layers) {
            layers.push_back({d.matrix(l.q, c.dim, c.dim, format),
                              d.matrix(l.k, c.kv_dim(), c.dim, format),
                              d.matrix(l.v, c.kv_dim(), c.dim, format),
                              d.matrix(l.o, c.dim, c.dim, format),
                              d.matrix(l.gate, c.hidden, c.dim, format),
                              d.matrix(l.up, c.hidden, c.dim, format),
                              d.matrix(l.down, c.dim, c.hidden, format),
                              copy(l.attention_norm, c.dim), copy(l.qb, c.dim),
                              copy(l.kb, c.kv_dim()), copy(l.vb, c.kv_dim()),
                              copy(l.ffn_norm, c.dim)});
        }
        norm = copy(m.norm, c.dim);
        std::vector<float> freq(c.head_dim / 2);
        for (int i = 0; i < c.head_dim / 2; ++i)
            freq[i] = std::pow(c.theta, -2.0f * i / c.head_dim);
        frequencies = copy(freq.data(), c.head_dim / 2);
        const auto cache_size = std::size_t(c.layers) * context * c.kv_dim();
        k_cache = floats(cache_size);
        v_cache = floats(cache_size);
        tokens = d.allocate(chunk * sizeof(int));
        x = floats(chunk * c.dim);
        h = floats(chunk * c.dim);
        q = floats(chunk * c.dim);
        k = floats(chunk * c.kv_dim());
        v = floats(chunk * c.kv_dim());
        attended = floats(chunk * c.dim);
        residual = floats(chunk * c.dim);
        gate = floats(chunk * c.hidden);
        up = floats(chunk * c.hidden);
        if (attention == Attention::classic)
            scores = floats(std::size_t(chunk) * c.heads * context);
        device_logits = floats(c.vocab);
        logits.resize(c.vocab);
        d.sync();
    }
};

Engine::Engine(Device& device, const Model& model, int context, int chunk, Format format,
               Kernel kernel, Attention attention) {
    if (context < 1 || context > model.config.max_context || chunk < 1 || chunk > 256)
        throw std::invalid_argument("context exceeds model limit or chunk outside [1, 256]");
    state_ = std::make_unique<State>(device, model, context, std::min(context, chunk),
                                     format, kernel, attention);
}

Engine::~Engine() = default;

void Engine::run(const int* tokens, int count, bool logits) {
    auto& s = *state_;
    auto& d = s.device;
    const auto& c = s.config;
    d.upload(s.tokens.get(), tokens, count * sizeof(int));
    d.embed(ptr(s.x), s.embedding, static_cast<const int*>(s.tokens.get()), count);
    for (int i = 0; i < c.layers; ++i) {
        const auto& l = s.layers[i];
        const auto cache_offset = std::size_t(i) * s.context * c.kv_dim();
        auto* keys = ptr(s.k_cache) + cache_offset;
        auto* vals = ptr(s.v_cache) + cache_offset;
        if (i == 0) {
            d.norm(ptr(s.h), ptr(s.x), ptr(l.attention_norm), count, c.dim, c.epsilon);
        } else {
            d.norm(ptr(s.h), ptr(s.x), ptr(s.residual), ptr(l.attention_norm),
                   count, c.dim, c.epsilon);
        }
        d.project(ptr(s.q), ptr(s.h), l.q, ptr(l.qb), count, s.kernel);
        d.project(ptr(s.k), ptr(s.h), l.k, ptr(l.kb), count, s.kernel);
        d.project(ptr(s.v), ptr(s.h), l.v, ptr(l.vb), count, s.kernel);
        d.cache(ptr(s.q), keys, vals, ptr(s.k), ptr(s.v), ptr(s.frequencies), c, position_, count);
        d.attend(ptr(s.attended), ptr(s.scores), ptr(s.q), keys, vals, c, position_, count, s.attention);
        d.project(ptr(s.residual), ptr(s.attended), l.o, nullptr, count, s.kernel);
        d.norm(ptr(s.h), ptr(s.x), ptr(s.residual), ptr(l.ffn_norm), count, c.dim, c.epsilon);
        d.project(ptr(s.gate), ptr(s.h), l.gate, nullptr, count, s.kernel);
        d.project(ptr(s.up), ptr(s.h), l.up, nullptr, count, s.kernel);
        d.swiglu(ptr(s.gate), ptr(s.up), count * c.hidden);
        d.project(ptr(s.residual), ptr(s.gate), l.down, nullptr, count, s.kernel);
    }
    if (logits) {
        const int offset = (count - 1) * c.dim;
        d.norm(ptr(s.h), ptr(s.x) + offset, ptr(s.residual) + offset, ptr(s.norm), 1, c.dim, c.epsilon);
        d.project(ptr(s.device_logits), ptr(s.h), s.output, nullptr, 1, s.kernel);
    }
    position_ += count;
}

void Engine::prefill_steps(const std::vector<int>& tokens) {
    if (tokens.empty() || tokens.size() > std::size_t(state_->context - position_))
        throw std::invalid_argument("prompt exceeds remaining context or is empty");
    for (int token : tokens)
        if (token < 0 || token >= state_->config.vocab)
            throw std::invalid_argument("token outside vocabulary");
    const int total = static_cast<int>(tokens.size());
    for (int offset = 0; offset < total;) {
        const int count = std::min(state_->chunk, total - offset);
        run(tokens.data() + offset, count, offset + count == total);
        offset += count;
    }
}

void Engine::decode_step(int token) {
    if (position_ >= state_->context || token < 0 || token >= state_->config.vocab)
        throw std::invalid_argument("context full or token outside vocabulary");
    run(&token, 1, true);
}

const std::vector<float>& Engine::prefill(const std::vector<int>& tokens) {
    prefill_steps(tokens);
    auto& s = *state_;
    s.device.download(s.logits.data(), s.device_logits.get(), s.config.vocab * sizeof(float));
    return s.logits;
}

const std::vector<float>& Engine::decode(int token) {
    decode_step(token);
    auto& s = *state_;
    s.device.download(s.logits.data(), s.device_logits.get(), s.config.vocab * sizeof(float));
    return s.logits;
}

int Engine::prefill_greedy(const std::vector<int>& tokens) {
    prefill_steps(tokens);
    return state_->device.argmax(ptr(state_->device_logits), state_->config.vocab);
}

int Engine::decode_greedy(int token) {
    decode_step(token);
    return state_->device.argmax(ptr(state_->device_logits), state_->config.vocab);
}

int sample(const std::vector<float>& logits, float temperature, int top_k,
           float top_p, std::mt19937& rng) {
    if (logits.empty() || !std::isfinite(temperature) || temperature < 0 ||
        top_k < 0 || !std::isfinite(top_p) || top_p <= 0 || top_p > 1)
        throw std::invalid_argument("invalid sampling options");
    if (temperature == 0) return int(std::max_element(logits.begin(), logits.end()) - logits.begin());

    std::vector<int> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    const auto descending = [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    };
    if (top_k > 0 && top_k < int(order.size())) {
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(), descending);
        order.resize(top_k);
    } else {
        std::sort(order.begin(), order.end(), descending);
    }
    std::vector<double> probabilities;
    probabilities.reserve(order.size());
    double total = 0;
    for (int id : order) {
        probabilities.push_back(std::exp((double(logits[id]) - logits[order[0]]) / temperature));
        total += probabilities.back();
    }
    double nucleus = 0;
    std::size_t count = 0;
    do {
        nucleus += probabilities[count++];
    } while (count < order.size() && nucleus < total * top_p);
    double draw = std::generate_canonical<double, 53>(rng) * nucleus;
    for (std::size_t i = 0; i < count; ++i) {
        draw -= probabilities[i];
        if (draw <= 0) return order[i];
    }
    return order[count - 1];
}

}  // namespace nano
