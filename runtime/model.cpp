#include "nanoinfer.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nano {

struct Model::Mapping {
    const char* data = nullptr;
    std::size_t size = 0;

    explicit Mapping(const std::string& path) {
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open model: " + path);
        struct stat stat_buffer {};
        const int status = fstat(fd, &stat_buffer);
        if (status == 0 && stat_buffer.st_size >= 64) {
            size = stat_buffer.st_size;
            const auto* address = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (address != MAP_FAILED) data = static_cast<const char*>(address);
        }
        close(fd);
        if (!data) throw std::runtime_error("cannot map model: " + path);
    }

    ~Mapping() { munmap(const_cast<char*>(data), size); }
};

Model::Model(const std::string& path) : mapping_(std::make_unique<Mapping>(path)) {
    const char* header = mapping_->data;
    if (std::memcmp(header, "NANOv001", 8) != 0)
        throw std::runtime_error("unrecognized NanoInfer model");
    const auto read_int = [header](int index) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(header + 8 + 4 * index);
        return std::uint32_t(bytes[0]) | (std::uint32_t(bytes[1]) << 8) |
               (std::uint32_t(bytes[2]) << 16) | (std::uint32_t(bytes[3]) << 24);
    };
    const auto integer = [&](int index, int maximum, int minimum = 1) {
        const auto value = read_int(index);
        if (value < unsigned(minimum) || value > unsigned(maximum))
            throw std::runtime_error("invalid dimension or flag in model header");
        return static_cast<int>(value);
    };
    const auto floating = [&](int index) {
        const auto bits = read_int(index);
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        if (!std::isfinite(value) || value <= 0)
            throw std::runtime_error("invalid normalization or RoPE parameter");
        return value;
    };
    config = {integer(0, 8192), integer(1, 32768), integer(2, 128),
              integer(3, 128), integer(4, 128), integer(5, 256),
              integer(6, 262144), integer(7, 131072), integer(8, 262143, 0),
              bool(integer(9, 1, 0)), bool(integer(10, 1, 0)), floating(11), floating(12)};
    const auto& c = config;
    if (c.heads * c.head_dim != c.dim || c.heads % c.kv_heads ||
        c.head_dim % 2 || c.eos >= c.vocab || read_int(13))
        throw std::runtime_error("inconsistent model dimensions or unsupported flags");

    std::size_t offset = 64;
    const auto take = [&](int rows, int cols = 1) {
        const auto count = std::size_t(rows) * cols;
        if (count > (mapping_->size - offset) / sizeof(float))
            throw std::runtime_error("truncated model weights");
        const auto* tensor = reinterpret_cast<const float*>(header + offset);
        offset += count * sizeof(float);
        return tensor;
    };
    embedding = take(c.vocab, c.dim);
    layers.reserve(c.layers);
    for (int i = 0; i < c.layers; ++i) {
        LayerView l{};
        l.attention_norm = take(c.dim);
        l.q = take(c.dim, c.dim);
        l.k = take(c.kv_dim(), c.dim);
        l.v = take(c.kv_dim(), c.dim);
        if (c.bias) {
            l.qb = take(c.dim);
            l.kb = take(c.kv_dim());
            l.vb = take(c.kv_dim());
        }
        l.o = take(c.dim, c.dim);
        l.ffn_norm = take(c.dim);
        l.gate = take(c.hidden, c.dim);
        l.up = take(c.hidden, c.dim);
        l.down = take(c.dim, c.hidden);
        layers.push_back(l);
    }
    norm = take(c.dim);
    output = c.tied ? embedding : take(c.vocab, c.dim);
    if (offset != mapping_->size) throw std::runtime_error("unexpected trailing model data");
}

Model::~Model() = default;

}  // namespace nano
