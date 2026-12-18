/* demo-meta
{
  "id": "cutlass.gemm.collective_mma_kernel_conversion_mode",
  "learned": false,
  "title": "CollectiveMma::KernelConversionMode · 读取主循环的转换模式",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "CollectiveMma::KernelConversionMode": "读取混合输入主循环从窄操作数配置推导出的转换枚举值。"
  },
  "knowledge_points": [
    "Hopper 分组主循环用 INT4 和 (INT4, BF16) 分别选择直接转换和乘尺度。"
  ],
  "prerequisites": [
    "cutlass.gemm.mixed_input_conversion_mode",
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.kernel_ptr_array_cooperative",
    "cutlass.gemm.tensor_op",
    "cute.layout.shape",
    "cutlass.gemm.stage_auto",
    "cute.layout.size",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.bf16",
    "cutlass.numeric.int4",
    "cutlass.epilogue.tuple"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

namespace Gemm = cutlass::gemm;
namespace collective = Gemm::collective;

using Narrow = cutlass::int4b_t;
using Wide = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using HopperCluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
using Mode = cutlass::detail::ConversionMode;

template<class Arch, class Input, class LayoutA, class LayoutB, class Tile, class Cluster, class Schedule>
using Mainloop = typename collective::CollectiveBuilder<
    Arch, cutlass::arch::OpClassTensorOp, Input, LayoutA, 32,
    Wide, LayoutB, 8, float, Tile, Cluster, collective::StageCountAuto, Schedule>::CollectiveOp;

template<class Input>
using Hopper = Mainloop<
    cutlass::arch::Sm90, Input, Row*, Col*, cute::Shape<cute::_128, cute::_16, cute::_128>,
    HopperCluster, Gemm::KernelPtrArrayTmaWarpSpecializedCooperative>;

template<class CollectiveMma>
constexpr Mode conversion_mode = CollectiveMma::KernelConversionMode;

int main() {
    {
        using Direct = Hopper<Narrow>;
        using Scaled = Hopper<cute::tuple<Narrow, Wide>>;
        static_assert(conversion_mode<Direct> == Mode::DirectConvert);
        static_assert(conversion_mode<Scaled> == Mode::ConvertAndScale);
    }
}
