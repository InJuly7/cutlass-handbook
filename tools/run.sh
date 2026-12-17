#!/usr/bin/env bash
# Run from anywhere. Keep all binaries outside the learning tree.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-host}
case "$mode" in
  host|build|h20|sm100) ;;
  *) echo "usage: $0 [host|build|h20|sm100]" >&2; exit 2 ;;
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
        arch=$(sed -n 's/^  "cuda_arch": "\([^"]*\)",$/\1/p' "$src")
        arch=${arch:-sm_90a}
        if [[ "$mode" == h20 && "$arch" != sm_90a ]]; then continue; fi
        if [[ "$mode" == sm100 && "$arch" != sm_100a ]]; then continue; fi
        if grep -q '^  "compile_only": true,' "$src"; then
            "$nvcc" -std=c++17 --expt-relaxed-constexpr -arch="$arch" "${includes[@]}" \
                -rdc=true --ptx "$src" -o "$bin.ptx"
            echo "PTX $src"
            continue
        fi
        cuda_link_flags=()
        if grep -q '^  "cuda_rdc": true[, ]*$' "$src"; then
            cuda_link_flags+=(-rdc=true)
        fi
        "$nvcc" -std=c++17 --expt-relaxed-constexpr -arch="$arch" "${includes[@]}" \
            "${cuda_link_flags[@]}" "$src" -o "$bin"
        if [[ "$mode" == build ]]; then
            echo "BUILT $src"
            continue
        fi
    else
        if [[ "$mode" == sm100 ]]; then continue; fi
        "${CXX:-g++}" -std=c++17 "${includes[@]}" -I"$cuda/include" -I"$cuda/include/cccl" "$src" -o "$bin"
    fi
    "$bin"
    echo "PASS $src"
done
