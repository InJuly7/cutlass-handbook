/* demo-meta
{
  "id": "cutlass.epilogue.collective.collective_epilogue",
  "learned": false,
  "title": "collective::CollectiveEpilogue · 从调度策略和布局组成 CTA 尾处理",
  "standard": "c++17",
  "section": "cutlass/epilogue/collective",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "collective::CollectiveEpilogue": "按调度策略及其类型参数选择 CTA 尾处理特化."
  },
  "knowledge_points": [
    "取回 Hopper TMA 构建器生成的模板参数，用 CollectiveEpilogue 重新实例化，核对两个类型一致."
  ],
  "prerequisites": [
    "cutlass.gemm.kernel_collective_epilogue",
    "cutlass.gemm.epi_tma"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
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
    float, float, H, Row, 8, H, Col, 8, cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;

template<class>
struct Describe;

template<class Dispatch, class... Parameters>
struct Describe<cutlass::epilogue::collective::CollectiveEpilogue<Dispatch, Parameters...>> {
    using Type = cutlass::epilogue::collective::CollectiveEpilogue<Dispatch, Parameters...>;
};

int main() {
    using Built = typename Describe<End>::Type;
    static_assert(std::is_same_v<Built,End>);
    static_assert(sizeof(Built)>0);
}
