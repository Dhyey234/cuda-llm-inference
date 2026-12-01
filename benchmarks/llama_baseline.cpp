// Optional, standalone llama.cpp baseline. The native inference executable never links this library.
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point since) {
    return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}

struct Trial {
    double prefill, ttft, decode = 0;
    std::vector<double> steps;
    std::vector<int> generated;
};

struct Backend {
    explicit Backend(const char* plugins) {
        ggml_backend_load_all_from_path(plugins);
        llama_backend_init();
    }
    ~Backend() { llama_backend_free(); }
};

void evaluate(llama_context* ctx, llama_token* tokens, int count, bool logits) {
    std::vector<int8_t> outputs(count, 0);
    outputs.back() = logits;
    const llama_batch batch{count, tokens, nullptr, nullptr, nullptr, nullptr, outputs.data()};
    if (llama_decode(ctx, batch) != 0) throw std::runtime_error("llama_decode failed");
}

void run(int argc, char** argv) {
    if (argc != 8)
        throw std::invalid_argument("usage: llama_baseline PLUGIN_DIR MODEL IDS CHUNK NEW_TOKENS WARMUP REPEATS");
    std::istringstream ids(argv[3]);
    std::vector<llama_token> tokens;
    std::string id;
    while (std::getline(ids, id, ',')) tokens.push_back(std::stoi(id));
    const int chunk = std::stoi(argv[4]), generated = std::stoi(argv[5]);
    const int warmup = std::stoi(argv[6]), repeats = std::stoi(argv[7]);
    if (tokens.empty() || chunk < 1 || generated < 2 || warmup < 0 || repeats < 1)
        throw std::invalid_argument("invalid benchmark dimensions");
    const auto load_start = Clock::now();
    Backend backend(argv[1]);
    if (!llama_supports_gpu_offload() || !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU))
        throw std::runtime_error("llama.cpp GPU backend unavailable");
    auto model_options = llama_model_default_params();
    model_options.n_gpu_layers = -1;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[2], model_options), llama_model_free);
    if (!model) throw std::runtime_error("could not load the GGUF model");
    auto options = llama_context_default_params();
    options.n_ctx = tokens.size() + generated;
    options.n_batch = chunk;
    options.n_ubatch = chunk;
    options.n_threads = 2;
    options.n_threads_batch = 2;
    options.type_k = GGML_TYPE_F32;
    options.type_v = GGML_TYPE_F32;
    options.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), options), llama_free);
    if (!ctx) throw std::runtime_error("could not create a llama.cpp context");
    const double load_ms = elapsed(load_start);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const auto select = [&] {
        const float* logits = llama_get_logits_ith(ctx.get(), -1);
        if (!logits) throw std::runtime_error("llama.cpp did not return logits");
        return llama_token(std::max_element(logits, logits + vocab) - logits);
    };

    std::vector<Trial> trials;
    for (int r = -warmup; r < repeats; ++r) {
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        const auto start = Clock::now();
        for (int i = 0; i < int(tokens.size()); i += chunk) {
            const int rows = std::min(chunk, int(tokens.size()) - i);
            evaluate(ctx.get(), tokens.data() + i, rows, i + rows == int(tokens.size()));
        }
        llama_synchronize(ctx.get());
        Trial result{};
        result.prefill = elapsed(start);
        auto next = select();
        result.ttft = elapsed(start);
        result.generated.push_back(next);
        for (int i = 1; i < generated; ++i) {
            const auto step = Clock::now();
            evaluate(ctx.get(), &next, 1, true);
            next = select();
            const double ms = elapsed(step);
            result.steps.push_back(ms);
            result.decode += ms;
            result.generated.push_back(next);
        }
        if (r >= 0) trials.push_back(std::move(result));
    }
    std::cout << std::setprecision(9) << "{\"load_ms\":" << load_ms
              << ",\"allocated_bytes\":null,\"peak_bytes\":null,\"generated\":[";
    for (std::size_t i = 0; i < trials[0].generated.size(); ++i)
        std::cout << (i ? "," : "") << trials[0].generated[i];
    std::cout << "],\"trials\":[";
    for (std::size_t i = 0; i < trials.size(); ++i) {
        const auto& trial = trials[i];
        std::cout << (i ? "," : "") << "{\"prefill_ms\":" << trial.prefill
                  << ",\"ttft_ms\":" << trial.ttft << ",\"decode_ms\":" << trial.decode
                  << ",\"decode_steps_ms\":[";
        for (std::size_t j = 0; j < trial.steps.size(); ++j)
            std::cout << (j ? "," : "") << trial.steps[j];
        std::cout << "]}";
    }
    std::cout << "]}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
