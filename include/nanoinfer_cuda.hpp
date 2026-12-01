#pragma once
#include "nanoinfer.hpp"
#include <cuda_runtime_api.h>

namespace nano {
cudaStream_t cuda_stream(Device& device);
}
