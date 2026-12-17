/* demo-meta
{
  "id": "cutlass.epilogue.fusion_callbacks",
  "learned": false,
  "title": "FusionCallbacks · 按调度策略选出回调和形参结构",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FusionCallbacks": "按调度策略选出回调和形参结构"
  },
  "knowledge_points": [
    "使用相同的线性组合标签, 实例化两个不同 fragment 宽度的 SM90 调度回调, 检查各自的初始 alpha 和 beta."
  ],
  "prerequisites": [
    "cutlass.epilogue.fusion_linear_combination",
    "cutlass.epilogue.sm90_tma_dispatch",
    "cute.layout.shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;
namespace fusion = cutlass::epilogue::fusion;

int main() {
    using Dispatch = cutlass::epilogue::Sm90TmaWarpSpecialized<2, 2, 8, false, false>;
    using Tile = Shape<_128, _128, _64>;
    using Subtile = Shape<_64, _32>;

    using Operation = fusion::LinearCombination<float, float>;
    using Wider = cutlass::epilogue::Sm90TmaWarpSpecialized<2, 2, 16, false, false>;
    using First = fusion::FusionCallbacks<Dispatch, Operation, Tile, Subtile>;
    using Second = fusion::FusionCallbacks<Wider, Operation, Tile, Subtile>;
    static_assert(!std::is_same_v<First, Second>);
    First::Arguments a{};
    Second::Arguments b{};
    assert(a.alpha == 1 && a.beta == 0 && b.alpha == 1 && b.beta == 0);
}
