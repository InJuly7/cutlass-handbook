/* demo-meta
{
  "id": "cutlass.gemm.block_scaled_arguments_ptr_sfa",
  "learned": false,
  "title": "Arguments::ptr_SFA · 绑定 A 的尺度存储地址",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Arguments::ptr_SFA": "绑定 A 的尺度存储地址"
  },
  "knowledge_points": [
    "Hopper FP8 普通主循环绑定一个 float 尺度数组，分组主循环绑定两个独立数组的地址表。"
  ],
  "prerequisites": [
    "cutlass.gemm.hopper_blockwise_cooperative",
    "cutlass.gemm.hopper_ptr_array_blockwise_cooperative",
    "cutlass.gemm.blockwise_deduce_layout_sfa",
    "cutlass.gemm.blockwise_deduce_layout_sfb",
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cute.layout.size",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.float_e2m1_t",
    "cutlass.numeric.nv_float4_t",
    "cutlass.gemm.tensor_op",
    "cutlass.numeric.float_ue4m3_t",
    "cutlass.epilogue.tuple",
    "cute.arch.float_e4m3"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
namespace G = cutlass::gemm;
using Fp8 = cutlass::float_e4m3_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _128, _128>;
using Cluster = Shape<_1, _2, _1>;
using ScaleConfig = cutlass::detail::Sm90BlockwiseScaleConfig<1, 128, 128>;
using A = decltype(ScaleConfig::deduce_layoutSFA());
using B = decltype(ScaleConfig::deduce_layoutSFB());
using RegularMma = G::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    Fp8, cute::tuple<Row, A>, 16, Fp8, cute::tuple<Column, B>, 16,
    float, TileShape, Cluster, G::collective::StageCountAutoCarveout<0>,
    G::KernelTmaWarpSpecializedCooperativeFP8Blockwise>::CollectiveOp;
using GroupedMma = G::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    Fp8, cute::tuple<Row*, A*>, 16, Fp8, cute::tuple<Column*, B*>, 16,
    float, TileShape, Cluster, G::collective::StageCountAutoCarveout<0>,
    G::KernelPtrArrayTmaWarpSpecializedCooperativeFP8Blockwise>::CollectiveOp;

int main() {
    using Arguments = RegularMma::Arguments;
    using GroupedArguments = GroupedMma::Arguments;
    const float scales[]{2.f, 4.f};
    const float* groups[]{&scales[0], &scales[1]};
    Arguments regular{};
    GroupedArguments grouped{};
    regular.ptr_SFA = scales;
    grouped.ptr_SFA = groups;
    static_assert(std::is_same_v<decltype(Arguments::ptr_SFA), const float*>);
    static_assert(std::is_same_v<decltype(GroupedArguments::ptr_SFA), const float**>);
    assert(regular.ptr_SFA[1] == 4.f);
    assert(grouped.ptr_SFA[0][0] == 2.f && grouped.ptr_SFA[1][0] == 4.f);
}
