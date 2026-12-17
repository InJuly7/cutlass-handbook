/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.gemv_epilogue_elementsfd",
  "learned": false,
  "title": "GemvEpilogueWithScalingFactor::ElementSFD · 读取输出缩放的存储元素",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemvEpilogueWithScalingFactor::ElementSFD": "读取输出缩放的存储元素"
  },
  "knowledge_points": [
    "FP4 结果的缩放因子采用 FP8 E4M3。检查尺度类型与配置一致。"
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
    using Selected = GemvEpilogueWithScalingFactor::ElementSFD;
    static_assert(std::is_same_v<Selected, Scale>);
}
