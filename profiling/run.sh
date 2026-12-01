#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${2:-results/local}
mkdir -p "$out"
export PYTHONPATH="$PWD/.tools/python${PYTHONPATH:+:$PYTHONPATH}"
sanitizer=${SANITIZER:-$PWD/.tools/cuda/bin/compute-sanitizer}
if [[ ! -x "$sanitizer" ]]; then sanitizer=compute-sanitizer; fi
nsys=${NSYS:-nsys}
ncu=${NCU:-ncu}
tokens=1,9038,2501,263,931,29892,727,471,263,2217,7826
target=(build/nanoinfer --model models/cache/tiny/model.nano --tokens "$tokens" --context 96
        --new-tokens 8 --warmup 1 --ignore-eos 1 --format q4 --selection device)
case "${1:-sanitizer}" in
  sanitizer)
    "$sanitizer" --tool memcheck --error-exitcode 99 build/nanoinfer_tests cuda
    "$sanitizer" --tool racecheck --error-exitcode 99 build/nanoinfer_tests cuda
    "$sanitizer" --tool initcheck --error-exitcode 99 "${target[@]}"
    ;;
  systems)
    "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true \
      -o "$out/tiny-q4" "${target[@]}"
    "$nsys" stats --format csv --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum \
      "$out/tiny-q4.nsys-rep"
    ;;
  compute)
    "$ncu" --target-processes all --kernel-name 'regex:matvec' --launch-count 1 \
      --section SpeedOfLight --section Occupancy --section MemoryWorkloadAnalysis "${target[@]}"
    ;;
  *)
    echo "usage: $0 [sanitizer|systems|compute] [output-directory]" >&2
    exit 2
    ;;
esac
