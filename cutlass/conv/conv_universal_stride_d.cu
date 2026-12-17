/* demo-meta
{
  "id": "cutlass.conv.conv_universal_stride_d",
  "learned": false,
  "title": "ConvUniversal::StrideD · 核对三维卷积 D 的内核步长",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ConvUniversal::StrideD": "公开卷积尾处理用来访问 D 的步长类型."
  },
  "knowledge_points": [
    "用 SM100 三维 Dgrad 检查内核公开的 D 步长与尾处理参数字段类型一致."
  ],
  "prerequisites": [
    "cutlass.conv.conv_universal"
  ],
  "cuda_arch": "sm_100a"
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
using Arch = cutlass::arch::Sm100;
using H = cutlass::half_t;
using NDHWC = cutlass::layout::TensorNDHWC;
using Math = cutlass::arch::OpClassTensorOp;
using TileMNK = Shape<_128,_128,Shape<_64>>;
using Cluster = Shape<_1,_1,_1>;
namespace epi = cutlass::epilogue::collective;
using End = epi::CollectiveBuilder<Arch,Math,TileMNK,Cluster,epi::EpilogueTileAuto,float,float,
    H,NDHWC,8,H,NDHWC,8,epi::EpilogueScheduleAuto>::CollectiveOp;
using Main = cutlass::conv::collective::CollectiveBuilder<Arch,Math,cutlass::conv::Operator::kDgrad,
    H,NDHWC,8,H,NDHWC,8,float,TileMNK,Cluster,
    cutlass::conv::collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>,
    cutlass::conv::collective::KernelScheduleAuto>::CollectiveOp;
using Problem = cutlass::conv::ConvProblemShape<cutlass::conv::Operator::kDgrad,3>;
using Kernel = cutlass::conv::kernel::ConvUniversal<Problem,Main,End>;

int main() {
    using ConvUniversal = Kernel;
    using Declared = ConvUniversal::StrideD;
    using ArgumentStride = decltype(Kernel::Arguments{}.epilogue.dD);
    static_assert(std::is_same_v<Declared,ArgumentStride>);
}
