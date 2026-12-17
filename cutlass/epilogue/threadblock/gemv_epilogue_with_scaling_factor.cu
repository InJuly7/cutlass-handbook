/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.gemv_epilogue_with_scaling_factor",
  "learned": false,
  "title": "GemvEpilogueWithScalingFactor · 为 FP4 输出配置逐组缩放",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemvEpilogueWithScalingFactor": "为 FP4 输出配置逐组缩放"
  },
  "knowledge_points": [
    "16 个输出元素共享一个缩放因子。尾处理固定使用 16 行 × 8 列的线程布局，为每行保留一个 FP32 中间值。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.layout.column_major",
    "cutlass.numeric.float_e2m1_t",
    "cute.arch.float_e4m3"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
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

int main() {
    using Storage = GemvEpilogueWithScalingFactor::SharedStorage;
    static_assert(GemvEpilogueWithScalingFactor::kThreadCount == 128);
    static_assert(sizeof(Storage::reduction_buffer) == 16 * sizeof(float));
}
