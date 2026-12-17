/* demo-meta
{
  "id": "cutlass.gemm.gemv.device_gemv_block_scaled",
  "learned": false,
  "title": "device::GemvBlockScaled · 把块缩放内核绑定到设备包装器",
  "standard": "c++17",
  "section": "cutlass/gemm/gemv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "device::GemvBlockScaled": "把块缩放内核绑定到设备包装器"
  },
  "knowledge_points": [
    "设备包装器接收内核定义的 Arguments，行主序 A 使用 8×16 的线程块。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemv.kernel_gemv_block_scaled"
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
    static_assert(std::is_same_v<Device::Arguments, Kernel::Arguments>);
    auto block = Device::get_block_shape();
    assert(block.x == 8 && block.y == 16 && block.z == 1);
}
