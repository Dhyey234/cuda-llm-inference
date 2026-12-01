#include "nanoinfer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace {

using Clock = std::chrono::steady_clock;
using Options = std::unordered_map<std::string, std::string>;

Options parse(int argc, char** argv) {
    Options options{{"--backend", "cuda"}, {"--format", "f32"}, {"--kernel", "tiled"},
                    {"--attention", "classic"}, {"--context", "256"}, {"--chunk", "32"},
                    {"--new-tokens", "32"}, {"--temperature", "0"}, {"--top-k", "0"},
                    {"--top-p", "1"}, {"--seed", "42"}, {"--warmup", "0"}, {"--repeat", "1"},
                    {"--logits", ""}, {"--model", ""}, {"--tokens", ""}, {"--ignore-eos", "0"},
                    {"--metrics", ""}, {"--trace", ""}, {"--selection", "host"}};
    for (int i = 1; i < argc; i += 2) {
        if (!options.count(argv[i]) || i + 1 >= argc)
            throw std::invalid_argument(std::string("unknown option or missing value: ") + argv[i]);
        options[argv[i]] = argv[i + 1];
    }
    return options;
}

int integer(const std::string& text) {
    std::size_t used;
    const int value = std::stoi(text, &used);
    if (used != text.size()) throw std::invalid_argument("invalid integer: " + text);
    return value;
}

float number(const std::string& text) {
    std::size_t used;
    const float value = std::stof(text, &used);
    if (used != text.size() || !std::isfinite(value))
        throw std::invalid_argument("invalid number: " + text);
    return value;
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::vector<int> read_tokens(std::string text) {
    if (text.empty() || text.back() == ',') throw std::invalid_argument("empty token input");
    std::istringstream stream(std::move(text));
    std::vector<int> tokens;
    std::string field;
    while (std::getline(stream, field, ',')) tokens.push_back(integer(field));
    return tokens;
}

void write_logits(std::ofstream& out, const std::vector<float>& logits) {
    out.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
    if (!out) throw std::runtime_error("cannot write logits");
}

struct Trial {
    double prefill, ttft, decode;
    std::vector<double> steps;
    std::vector<int> tokens;
};

int run(const Options& args) {
    const auto get = [&](const char* key) -> const std::string& { return args.at(key); };
    const auto tokens = read_tokens(get("--tokens"));
    const int context = integer(get("--context")), chunk = integer(get("--chunk"));
    const int count = integer(get("--new-tokens")), warmup = integer(get("--warmup"));
    const int repeat = integer(get("--repeat")), top_k = integer(get("--top-k"));
    const int seed = integer(get("--seed")), ignore_eos = integer(get("--ignore-eos"));
    const float temperature = number(get("--temperature")), top_p = number(get("--top-p"));
    if (count < 0 || warmup < 0 || repeat < 1 || warmup > 1000 || repeat > 1000 ||
        context < 1 || tokens.size() > std::size_t(context) ||
        count > context - int(tokens.size()) + 1 || ignore_eos < 0 || ignore_eos > 1)
        throw std::invalid_argument("invalid token budget, repeat count or EOS flag");
    if (temperature < 0 || top_k < 0 || top_p <= 0 || top_p > 1)
        throw std::invalid_argument("invalid sampling options");
    const std::unordered_map<std::string, nano::Format> formats{
        {"f32", nano::Format::f32}, {"f16", nano::Format::f16},
        {"q8", nano::Format::q8}, {"q4", nano::Format::q4}};
    const std::unordered_map<std::string, nano::Kernel> kernels{
        {"naive", nano::Kernel::naive}, {"tiled", nano::Kernel::tiled},
        {"vector-quant", nano::Kernel::vector_quant}};
    const std::unordered_map<std::string, nano::Attention> attentions{
        {"classic", nano::Attention::classic}, {"online", nano::Attention::online}};
    const auto lookup = [&](const auto& map, const char* key) {
        const auto found = map.find(get(key));
        if (found == map.end()) throw std::invalid_argument(std::string("invalid value for ") + key);
        return found->second;
    };
    const auto format = lookup(formats, "--format");
    const auto kernel = lookup(kernels, "--kernel");
    const auto attention = lookup(attentions, "--attention");

    const bool device_selection = get("--selection") == "device";
    if ((!device_selection && get("--selection") != "host") ||
        (device_selection && (count == 0 || temperature != 0 || get("--backend") != "cuda" ||
                              !get("--logits").empty() || !get("--trace").empty())))
        throw std::invalid_argument("device selection requires CUDA greedy generation without a logit dump");

    const auto load_start = Clock::now();
    std::unique_ptr<nano::Device> device;
    if (get("--backend") == "cpu") device = nano::cpu_device();
#ifdef NANOINFER_CUDA
    if (get("--backend") == "cuda") device = nano::cuda_device();
#endif
    if (!device) throw std::invalid_argument("backend unavailable: " + get("--backend"));
    nano::Model model(get("--model"));
    nano::Engine engine(*device, model, context, chunk, format, kernel, attention);
    const double load_ms = elapsed(load_start);

    std::ofstream logits_file, trace_file;
    if (!get("--logits").empty()) {
        logits_file.open(get("--logits"), std::ios::binary);
        if (!logits_file) throw std::runtime_error("cannot open logits output");
    }
    if (!get("--trace").empty()) {
        trace_file.open(get("--trace"), std::ios::binary);
        if (!trace_file) throw std::runtime_error("cannot open trace output");
    }

    std::vector<Trial> trials;
    for (int iteration = -warmup; iteration < repeat; ++iteration) {
        engine.reset();
        std::mt19937 rng(seed);
        Trial trial{};
        const auto prefill_start = Clock::now();
        const std::vector<float>* logits = nullptr;
        int first = 0;
        if (device_selection) first = engine.prefill_greedy(tokens);
        else logits = &engine.prefill(tokens);
        trial.prefill = elapsed(prefill_start);
        for (int step = 0; step < count; ++step) {
            const auto step_start = Clock::now();
            int next;
            if (device_selection) {
                next = step ? engine.decode_greedy(trial.tokens.back()) : first;
            } else {
                if (step) logits = &engine.decode(trial.tokens.back());
                next = nano::sample(*logits, temperature, top_k, top_p, rng);
            }
            if (step) trial.steps.push_back(elapsed(step_start));
            else trial.ttft = elapsed(prefill_start);
            trial.tokens.push_back(next);
            if (iteration == 0 && trace_file.is_open()) write_logits(trace_file, *logits);
            if (!ignore_eos && next == model.config.eos) break;
        }
        for (double ms : trial.steps) trial.decode += ms;
        if (iteration == 0 && logits_file.is_open()) write_logits(logits_file, *logits);
        if (iteration >= 0) trials.push_back(std::move(trial));
    }
    std::cout << "{\"tokens\":[";
    for (std::size_t i = 0; i < trials.front().tokens.size(); ++i)
        std::cout << (i ? "," : "") << trials.front().tokens[i];
    std::cout << "]}\n";
    if (!get("--metrics").empty()) {
        std::ofstream result(get("--metrics"));
        result << std::setprecision(9) << "{\"load_ms\":" << load_ms
               << ",\"allocated_bytes\":" << device->allocated() << ",\"peak_bytes\":" << device->peak()
               << ",\"prompt_tokens\":" << tokens.size() << ",\"trials\":[";
        for (std::size_t i = 0; i < trials.size(); ++i) {
            const auto& t = trials[i];
            result << (i ? "," : "") << "{\"prefill_ms\":" << t.prefill << ",\"ttft_ms\":" << t.ttft
                   << ",\"decode_ms\":" << t.decode << ",\"decode_steps_ms\":[";
            for (std::size_t j = 0; j < t.steps.size(); ++j)
                result << (j ? "," : "") << t.steps[j];
            result << "]}";
        }
        result << "]}\n";
        if (!result) throw std::runtime_error("cannot write metrics");
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "nanoinfer --model FILE --tokens ID,ID,... [--backend cpu|cuda]\n"
                     "  --format f32|f16|q8|q4 --kernel naive|tiled|vector-quant --attention classic|online\n"
                     "  --context N --chunk N --new-tokens N --temperature F --top-k N --top-p F --seed N\n"
                     "  --repeat N --warmup N --ignore-eos 0|1 --selection host|device --metrics FILE --logits FILE --trace FILE\n";
        return 0;
    }
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "nanoinfer: " << error.what() << '\n';
        return 1;
    }
}
