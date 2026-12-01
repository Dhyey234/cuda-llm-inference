# NVIDIA tools on this WSL host

Nsight Systems 2025.1.3 captured the CUDA runtime API calls for the TinyStories Q4 sample. Initialization through `cudaStreamCreateWithFlags` accounted for about 444 ms of accumulated API time. The trace also recorded 1,469 kernel submissions with a median host API duration of 4.4 µs, 159 allocations and 135 explicit stream synchronizations. This profile includes startup and teardown. CPU API durations can include waiting and should not be interpreted as device kernel latency. [Host API report](../results/profile-api.csv)

![CUDA runtime API profile](../assets/cuda-api-time.svg)

The trace contained no device-kernel or device-memory activities. Nsight Compute 2025.1.1 reported `ERR_NVGPUCTRPERM`, so achieved occupancy, cache hit rates, and DRAM-counter utilization remain unmeasured. Compute Sanitizer 2025.1 failed to initialize the WDDM debugger interface and did not instrument the CUDA tests. The host debugger and profiling permissions were left as configured. [Profile status](../results/profile-status.json)

CUDA event microbenchmarks still measured isolated kernels on the GPU. The compiled register counts, measured 128 MiB copy bandwidth and device specifications support the [optimization analysis](../OPTIMIZATION.md). They do not substitute for hardware counters. Host AddressSanitizer and UndefinedBehaviorSanitizer passed for the CPU primitives, malformed-model checks and TinyStories inference.

The post-restart attempts reproduced the same profiling limits. The sanitizer stopped at memcheck, so racecheck and initcheck remained unrun. [Repeat profile status](../results/restart/profile-status.json)

Run `profiling/run.sh` with `sanitizer`, `systems`, or `compute` to reproduce each attempt. To regenerate the API CSV, save the `systems` output and run `python3 profiling/export.py PATH_TO_LOG results/profile-api.csv`.
