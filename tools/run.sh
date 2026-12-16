#!/usr/bin/env bash
# Run from anywhere. Keep all binaries outside the learning tree.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-host}
case "$mode" in
  host|build|h20) ;;
  *) echo "usage: $0 [host|build|h20]" >&2; exit 2 ;;
esac
cuda=${CUDA_HOME:-/usr/local/cuda}
nvcc=${NVCC:-$cuda/bin/nvcc}
if [[ ! -x "$nvcc" ]]; then nvcc=nvcc; fi
includes=(-Ithird-party/cutlass/include -Ithird-party/cutlass/tools/util/include)
mkdir -p codex-output/bin
python3 tools/learning.py check
for src in cute/*/*.cpp cutlass/*/*.cpp cutlass/*/*.cu cute/*/*.cu; do
    [[ -f "$src" ]] || continue
    bin=codex-output/bin/${src//\//-}
    if [[ "$src" == *.cu ]]; then
        if [[ "$mode" == host ]]; then continue; fi
        "$nvcc" -std=c++17 --expt-relaxed-constexpr -arch=sm_90a "${includes[@]}" "$src" -o "$bin"
        if [[ "$mode" == build ]]; then
            echo "BUILT $src"
            continue
        fi
    else
        "${CXX:-g++}" -std=c++17 "${includes[@]}" -I"$cuda/include" -I"$cuda/include/cccl" "$src" -o "$bin"
    fi
    "$bin"
    echo "PASS $src"
done
