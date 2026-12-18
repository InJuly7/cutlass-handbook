/* demo-meta
{
  "id": "cutlass.conv.conv_collective_builder",
  "learned": false,
  "title": "conv::collective::CollectiveBuilder · 由卷积方向和布局生成 SM90 集体主循环",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "conv::collective::CollectiveBuilder": "由卷积方向和布局生成 SM90 集体主循环"
  },
  "knowledge_points": [
    "传入 NDHWC、三维输入梯度和 tile 形状，将尾处理共享内存作为自动级数计算的预留空间。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.epilogue_schedule",
    "cutlass.gemm.epilogue_tile",
    "cutlass.gemm.kernel_schedule",
    "cutlass.gemm.tensor_op",
    "cute.layout.shape",
    "cutlass.gemm.stage_count",
    "cutlass.conv.tensor_ndhwc",
    "cutlass.conv.operator",
    "cutlass.numeric.half_t",
    "cutlass.gemm.sm90",
    "cutlass.gemm.epi_tma"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/kernel_hardware_info.hpp>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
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

int main() {
    static_assert(Main::DispatchPolicy::NumSpatialDimensions == 3);
}
