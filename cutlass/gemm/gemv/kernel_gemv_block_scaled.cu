/* demo-meta
{
  "id": "cutlass.gemm.gemv.kernel_gemv_block_scaled",
  "learned": false,
  "title": "kernel::GemvBlockScaled · 为输入 FP4 元素配对 E4M3 尺度",
  "standard": "c++17",
  "section": "cutlass/gemm/gemv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "kernel::GemvBlockScaled": "为输入 FP4 元素配对 E4M3 尺度"
  },
  "knowledge_points": [
    "每次向量访问读取 32 个 FP4，覆盖两个各含 16 个元素的缩放组。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.gemv_epilogue_with_scaling_factor",
    "cutlass.layout.row_major",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/kernel/gemv_blockscaled.h>
#include <cutlass/gemm/device/gemv_blockscaled.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/arch/memory.h>
#include <cutlass/epilogue/threadblock/epilogue_with_scaling_factor.h>

using FP4 = cutlass::float_e2m1_t;
using Scale = cutlass::float_e4m3_t;
using Column = cutlass::layout::ColumnMajor;
using Threads = cutlass::gemm::GemmShape<16, 8>;
using GemvEpilogueWithScalingFactor = cutlass::epilogue::threadblock::GemvEpilogueWithScalingFactor<
    16, Threads, float, float, FP4, FP4, Scale, Column, Column>;

using Row = cutlass::layout::RowMajor;
using Kernel = cutlass::gemm::kernel::GemvBlockScaled<
    FP4, Row, FP4, FP4, cutlass::half_t, GemvEpilogueWithScalingFactor, 32>;

int main() {
    static_assert(Kernel::kElementsPerAccess == 32);
    static_assert(Kernel::kSFVecSize == 16);
    static_assert(Kernel::kSFPerAccess == 2);
}
