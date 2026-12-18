/* demo-meta
{
  "id": "cutlass.epilogue.collective.epilogue_make_dependency_tracking",
  "learned": false,
  "title": "epilogue::collective::make_dependency_tracking · 为依赖消费者启用正零尾处理",
  "standard": "c++17",
  "section": "cutlass/epilogue/collective",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "epilogue::collective::make_dependency_tracking": "当下游按数据有效位同步时，将融合尾处理改为带正零规整的舍入方式。"
  },
  "knowledge_points": [
    "编译期核对关闭时保留原类型，开启时与显式配置 PZO 的尾处理类型相同。"
  ],
  "prerequisites": [
    "cutlass.epilogue.collective.collective_epilogue",
    "cutlass.epilogue.round_to_nearest_pzo",
    "cutlass.epilogue.fusion_linear_combination",
    "cutlass.gemm.epilogue_tile"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/dependency_tracking.hpp>

namespace Epi = cutlass::epilogue;
namespace Collective = cutlass::epilogue::collective;
using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Tile = cute::Shape<cute::_128, cute::_64, cute::_64>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;

template<cutlass::FloatRoundStyle Rounding>
using Built = typename Collective::CollectiveBuilder<cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    Tile, Cluster, Collective::EpilogueTileAuto, float, float,
    H, Row, 8, H, Row, 8, Epi::TmaWarpSpecialized,
    Epi::fusion::LinearCombination<H, float, H, float, Rounding>>::CollectiveOp;

int main() {
    using Source = Built<cutlass::FloatRoundStyle::round_to_nearest>;
    using Expected = Built<cutlass::FloatRoundStyle::round_to_nearest_pzo>;
    using Unchanged = cutlass::epilogue::collective::make_dependency_tracking<Source, false>;
    using Tracked = cutlass::epilogue::collective::make_dependency_tracking<Source, true>;
    static_assert(std::is_same_v<Source, Unchanged>);
    static_assert(std::is_same_v<Expected, Tracked>);
}
