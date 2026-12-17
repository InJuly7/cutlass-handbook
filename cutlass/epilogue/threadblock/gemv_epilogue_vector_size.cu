/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.gemv_epilogue_vector_size",
  "learned": false,
  "title": "GemvEpilogueWithScalingFactor::kVectorSize · 读取每个输出尺度覆盖的元素数",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemvEpilogueWithScalingFactor::kVectorSize": "读取每个输出尺度覆盖的元素数"
  },
  "knowledge_points": [
    "每个尺度对应 16 个 FP4 输出，等于协作计算的行数。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.gemv_epilogue_with_scaling_factor"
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
    static_assert(GemvEpilogueWithScalingFactor::kVectorSize == Threads::kM);
}
