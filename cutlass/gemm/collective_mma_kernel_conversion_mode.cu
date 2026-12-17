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
    "Hopper 分组主循环用 INT4 和 (INT4, BF16) 分别选择直接转换和乘尺度。",
    "Blackwell 2 SM 主循环用 (INT4)、(INT4, BF16) 和 (INT4, BF16, BF16) 依次选择直接转换、乘尺度、乘尺度后加零点。"
  ],
  "prerequisites": [
    "cutlass.gemm.mixed_input_conversion_mode",
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.kernel_ptr_array_cooperative",
    "cutlass.gemm.sm100_mixed_input_2sm",
    "cutlass.gemm.tensor_op",
    "cute.layout.shape"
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
using BlackwellCluster = cute::Shape<cute::_2, cute::_1, cute::_1>;
using Mode = cutlass::detail::ConversionMode;

template<class Arch, class Input, class LayoutA, class LayoutB, class Tile, class Cluster, class Schedule>
using Mainloop = typename collective::CollectiveBuilder<
    Arch, cutlass::arch::OpClassTensorOp, Input, LayoutA, 32,
    Wide, LayoutB, 8, float, Tile, Cluster, collective::StageCountAuto, Schedule>::CollectiveOp;

template<class Input>
using Hopper = Mainloop<
    cutlass::arch::Sm90, Input, Row*, Col*, cute::Shape<cute::_128, cute::_16, cute::_128>,
    HopperCluster, Gemm::KernelPtrArrayTmaWarpSpecializedCooperative>;

template<class Input>
using Blackwell = Mainloop<
    cutlass::arch::Sm100, Input, Row, Col, cute::Shape<cute::_256, cute::_128, cute::_128>,
    BlackwellCluster, Gemm::KernelTmaWarpSpecialized2SmMixedInputSm100>;

template<class CollectiveMma>
constexpr Mode conversion_mode = CollectiveMma::KernelConversionMode;

int main() {
    {
        using Direct = Hopper<Narrow>;
        using Scaled = Hopper<cute::tuple<Narrow, Wide>>;
        static_assert(conversion_mode<Direct> == Mode::DirectConvert);
        static_assert(conversion_mode<Scaled> == Mode::ConvertAndScale);
    }
    {
        using Direct = Blackwell<cute::tuple<Narrow>>;
        using Scaled = Blackwell<cute::tuple<Narrow, Wide>>;
        using WithZero = Blackwell<cute::tuple<Narrow, Wide, Wide>>;
        static_assert(conversion_mode<Direct> == Mode::DirectConvert);
        static_assert(conversion_mode<Scaled> == Mode::ConvertAndScale);
        static_assert(conversion_mode<WithZero> == Mode::ConvertAndScaleWithZero);
    }
}
