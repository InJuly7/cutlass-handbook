/* demo-meta
{
  "id": "cutlass.conv.conv_universal_adapter",
  "learned": false,
  "title": "ConvUniversalAdapter · 为 CUTLASS 3.x 卷积内核生成设备调用入口",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ConvUniversalAdapter": "为 CUTLASS 3.x 卷积内核生成设备调用入口"
  },
  "knowledge_points": [
    "在模板中核对适配的内核类型和 Dgrad 方向。内核与适配层均使用同一组卷积参数。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.conv.conv_problem_shape",
    "cutlass.conv.conv_universal",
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
#include <cutlass/conv/device/conv_universal_adapter.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/conv/collective/collective_builder.hpp>
#include <cutlass/conv/convnd_problem_shape.hpp>
#include <cutlass/conv/kernel/conv_universal.hpp>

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
    using Conv = cutlass::conv::device::ConvUniversalAdapter<Kernel>;
    static_assert(std::is_same_v<typename Conv::ConvKernel,Kernel>);
    static_assert(Conv::kConvolutionalOperator == cutlass::conv::Operator::kDgrad);
}
