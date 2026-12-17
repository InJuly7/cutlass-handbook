/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.gemv_epilogue_layoutoutput",
  "learned": false,
  "title": "GemvEpilogueWithScalingFactor::LayoutOutput · 读取 FP4 输出视图的布局",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemvEpilogueWithScalingFactor::LayoutOutput": "读取 FP4 输出视图的布局"
  },
  "knowledge_points": [
    "输出是 M×1 的列向量。检查该别名保留传入的列主序布局。"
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
    using Selected = GemvEpilogueWithScalingFactor::LayoutOutput;
    static_assert(std::is_same_v<Selected, Column>);
}
