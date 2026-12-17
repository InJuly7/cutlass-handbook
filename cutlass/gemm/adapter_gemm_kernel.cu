/* demo-meta
{
  "id": "cutlass.gemm.adapter_gemm_kernel",
  "learned": false,
  "title": "GemmUniversalAdapter::GemmKernel · 从设备适配器取得绑定的内核",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversalAdapter::GemmKernel": "从设备适配器取得绑定的内核"
  },
  "knowledge_points": [
    "从适配器恢复 kernel 类型，并以恢复后的类型读取问题形状。"
  ],
  "prerequisites": [
    "cutlass.gemm.universal_adapter",
    "cutlass.gemm.kernel_problem_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
using namespace cute;
namespace Gemm = cutlass::gemm;
namespace Epi = cutlass::epilogue::collective;

using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using TileMNK = Shape<_128, _64, _64>;
using Cluster = Shape<_1, _1, _1>;
using Problem = Shape<int, int, int, int>;

using End = Epi::CollectiveBuilder<Arch, Op, TileMNK, Cluster, Epi::EpilogueTileAuto,
    float, float, H, Row, 8, H, Col, 8, Epi::EpilogueScheduleAuto>::CollectiveOp;
using Stages = Gemm::collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = Gemm::collective::CollectiveBuilder<Arch, Op, H, Row, 8, H, Row, 8,
    float, TileMNK, Cluster, Stages, Gemm::collective::KernelScheduleAuto>::CollectiveOp;
using Kernel = Gemm::kernel::GemmUniversal<Problem, Main, End>;
using GemmUniversalAdapter = Gemm::device::GemmUniversalAdapter<Kernel>;

int main() {
    using Bound = GemmUniversalAdapter::GemmKernel;
    static_assert(std::is_same_v<Bound, Kernel>);
    static_assert(std::is_same_v<Bound::ProblemShape, Problem>);
}
