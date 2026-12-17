/* demo-meta
{
  "id": "cutlass.gemm.kernel_collective_mainloop",
  "learned": false,
  "title": "GemmUniversal::CollectiveMainloop · 从内核取得主循环类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversal::CollectiveMainloop": "从内核取得主循环类型"
  },
  "knowledge_points": [
    "用内核导出的类型取回构建器生成的主循环，并验证它携带完整的参数类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.kernel_universal"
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
    using Bound = GemmUniversal::CollectiveMainloop;
    static_assert(std::is_same_v<Bound, Main>);
    static_assert(sizeof(Bound::Arguments) == sizeof(Main::Arguments));
}
