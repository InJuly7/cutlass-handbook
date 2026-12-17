/* demo-meta
{
  "id": "cutlass.gemm.kernel_problem_shape",
  "learned": false,
  "title": "GemmUniversal::ProblemShape · 从内核取得问题形状类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversal::ProblemShape": "从内核取得问题形状类型"
  },
  "knowledge_points": [
    "用内核的公开形状类型构造 (M,N,K,L)，验证运行时批次与 tile 尺寸相互独立。"
  ],
  "prerequisites": [
    "cutlass.gemm.kernel_universal",
    "cute.layout.get"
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
using GemmUniversal = Gemm::kernel::GemmUniversal<Problem, Main, End>;

int main() {
    static_assert(std::is_same_v<GemmUniversal::ProblemShape, Problem>);
    GemmUniversal::ProblemShape problem{35, 41, 57, 3};
    assert(get<0>(problem) == 35 && get<1>(problem) == 41);
    assert(get<2>(problem) == 57 && get<3>(problem) == 3);
}
