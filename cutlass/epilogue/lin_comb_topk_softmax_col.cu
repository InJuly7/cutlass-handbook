/* demo-meta
{
  "id": "cutlass.epilogue.lin_comb_topk_softmax_col",
  "learned": false,
  "title": "LinCombTopKSoftmaxCol · 将 Top-K Softmax 绑定到线性组合尾处理",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinCombTopKSoftmaxCol": "将 Top-K Softmax 绑定到线性组合尾处理"
  },
  "knowledge_points": [
    "实例化 Top-2 与 Top-4 的 SM90 回调, 验证 K 改变回调类型且 alpha、beta 的接口保持一致."
  ],
  "prerequisites": [
    "cutlass.epilogue.fusion_callbacks"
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

    using Tag = fusion::LinCombTopKSoftmaxCol<2, float, float>;
    using Callbacks = fusion::FusionCallbacks<Dispatch, Tag, Tile, Subtile>;
    using Other = fusion::FusionCallbacks<Dispatch, fusion::LinCombTopKSoftmaxCol<4,float,float>, Tile, Subtile>;
    static_assert(!std::is_same_v<Callbacks, Other>);
    Callbacks::Arguments args{};
    Other::Arguments other{};
    assert(args.alpha == other.alpha && args.beta == other.beta);
}
