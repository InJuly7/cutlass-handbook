/* demo-meta
{
  "id": "cutlass.conv.conv_universal",
  "learned": false,
  "title": "ConvUniversal · 组装三维输入梯度的 CUTLASS 3.x 卷积内核",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ConvUniversal": "组装三维输入梯度的 CUTLASS 3.x 卷积内核"
  },
  "knowledge_points": [
    "组合问题形状、主循环和尾处理，检查 Kernel 的 Arguments 类型可以实例化。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.conv.conv_problem_shape",
    "cutlass.gemm.epilogue_schedule",
    "cutlass.gemm.epilogue_tile",
    "cutlass.gemm.kernel_schedule",
    "cutlass.gemm.tensor_op",
    "cute.layout.shape",
    "cutlass.gemm.stage_count",
    "cutlass.conv.tensor_ndhwc",
    "cutlass.conv.conv_collective_builder",
    "cutlass.conv.operator",
    "cutlass.numeric.half_t",
    "cutlass.gemm.epi_tma"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/kernel_hardware_info.hpp>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/kernel/conv_universal.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/conv/collective/collective_builder.hpp>
#include <cutlass/conv/convnd_problem_shape.hpp>

using namespace cute;
using Arch = cutlass::arch::Sm90;
using H = cutlass::half_t;
using NDHWC = cutlass::layout::TensorNDHWC;
using Math = cutlass::arch::OpClassTensorOp;
using TileMNK = Shape<_64,_64,Shape<_64>>;
using Cluster = Shape<_1,_1,_1>;
namespace epi = cutlass::epilogue::collective;
using End = epi::CollectiveBuilder<Arch,Math,TileMNK,Cluster,epi::EpilogueTileAuto,float,float,
    H,NDHWC,8,H,NDHWC,8,cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using Main = cutlass::conv::collective::CollectiveBuilder<Arch,Math,cutlass::conv::Operator::kDgrad,
    H,NDHWC,8,H,NDHWC,8,float,TileMNK,Cluster,
    cutlass::conv::collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>,
    cutlass::conv::collective::KernelScheduleAuto>::CollectiveOp;
using Problem = cutlass::conv::ConvProblemShape<cutlass::conv::Operator::kDgrad,3>;
using Kernel = cutlass::conv::kernel::ConvUniversal<Problem,Main,End>;

int main() {
    static_assert(sizeof(typename Kernel::Arguments)>0);
}
