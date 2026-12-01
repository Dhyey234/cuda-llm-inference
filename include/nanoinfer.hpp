#pragma once

#include <cstddef>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace nano {

enum class Format { f32, f16, q8, q4 };
enum class Kernel { naive, tiled, vector_quant };
enum class Attention { classic, online };

struct Config {
    int dim, hidden, layers, heads, kv_heads, head_dim, vocab, max_context, eos;
    bool tied, bias;
    float epsilon, theta;
    int kv_dim() const { return kv_heads * head_dim; }
};

struct LayerView {
    const float *attention_norm, *q, *k, *v, *qb, *kb, *vb, *o;
    const float *ffn_norm, *gate, *up, *down;
};

class Model {
public:
    explicit Model(const std::string& path);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    Config config{};
    const float *embedding = nullptr, *norm = nullptr, *output = nullptr;
    std::vector<LayerView> layers;

private:
    struct Mapping;
    std::unique_ptr<Mapping> mapping_;
};

using Buffer = std::shared_ptr<void>;

struct Matrix {
    Buffer data, scales;
    int rows, cols;
    Format format;
};

class Device {
public:
    virtual ~Device() = default;
    virtual Buffer allocate(std::size_t bytes) = 0;
    virtual void upload(void* to, const void* from, std::size_t bytes) = 0;
    virtual void download(void* to, const void* from, std::size_t bytes) = 0;
    virtual void sync() = 0;
    virtual std::size_t allocated() const = 0;
    virtual std::size_t peak() const = 0;
    virtual Matrix matrix(const float* weights, int rows, int cols, Format format) = 0;
    virtual void unpack(float* out, const Matrix& mat) = 0;
    virtual void embed(float* out, const Matrix& mat, const int* tokens, int batch) = 0;
    virtual void project(float* out, const float* x, const Matrix& mat, const float* bias,
                         int batch, Kernel kernel) = 0;
    virtual void norm(float* out, const float* x, const float* w, int batch, int dim,
                      float epsilon) = 0;
    virtual void norm(float* out, float* x, const float* residual, const float* w,
                      int batch, int dim, float epsilon) = 0;
    virtual void cache(float* q, float* keys, float* values, const float* k, const float* v,
                       const float* frequencies, const Config& c, int start, int batch) = 0;
    virtual void attend(float* out, float* scores, const float* q, const float* keys,
                        const float* values, const Config& c, int start, int batch,
                        Attention variant) = 0;
    virtual void swiglu(float* gate, const float* up, int count) = 0;
    virtual void add(float* x, const float* residual, int count) = 0;
    virtual int argmax(const float* logits, int count) = 0;
};

std::unique_ptr<Device> cpu_device();
#ifdef NANOINFER_CUDA
std::unique_ptr<Device> cuda_device();
#endif

class Engine {
public:
    Engine(Device& device, const Model& model, int context, int chunk, Format format,
           Kernel kernel, Attention attention);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    const std::vector<float>& prefill(const std::vector<int>& tokens);
    const std::vector<float>& decode(int token);
    int prefill_greedy(const std::vector<int>& tokens);
    int decode_greedy(int token);
    void reset() { position_ = 0; }
    int position() const { return position_; }

private:
    struct State;
    std::unique_ptr<State> state_;
    int position_ = 0;
    void run(const int* tokens, int count, bool logits);
    void prefill_steps(const std::vector<int>& tokens);
    void decode_step(int token);
};

int sample(const std::vector<float>& logits, float temperature, int top_k,
           float top_p, std::mt19937& rng);

}  // namespace nano
