/* demo-meta
{
  "id": "cutlass.gemm.gemv.device_gemv_element_sfa",
  "learned": false,
  "title": "GemvBlockScaled::ElementSFA · 读取输入 A 的尺度元素",
  "standard": "c++17",
  "section": "cutlass/gemm/gemv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemvBlockScaled::ElementSFA": "读取输入 A 的尺度元素"
  },
  "knowledge_points": [
    "输入 A 的 E2M1 数值共享 E4M3 尺度。设备包装器公开内核的尺度类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemv.device_gemv_block_scaled"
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

using Device = cutlass::gemm::device::GemvBlockScaled<Kernel>;

int main() {
    using GemvBlockScaled = Device;
    using Factor = GemvBlockScaled::ElementSFA;
    static_assert(std::is_same_v<Factor, Scale>);
}
