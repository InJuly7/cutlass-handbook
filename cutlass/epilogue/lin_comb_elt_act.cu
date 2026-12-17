/* demo-meta
{
  "id": "cutlass.epilogue.lin_comb_elt_act",
  "learned": false,
  "title": "LinCombEltAct · 在线性组合后应用激活",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinCombEltAct": "在线性组合后应用激活"
  },
  "knowledge_points": [
    "从 ReLU 融合标签选出回调. 用 CPU 比较所得激活类型对负输入和正输入的作用."
  ],
  "prerequisites": [
    "cutlass.epilogue.fusion_callbacks",
    "cutlass.epilogue.relu"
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

    using Tag = fusion::LinCombEltAct<cutlass::epilogue::thread::ReLU, float, float>;
    using Callbacks = fusion::FusionCallbacks<Dispatch, Tag, Tile, Subtile>;
    static_assert(Tag::IsEltActSupported);
    Callbacks::Arguments args{};
    assert(args.alpha == 1 && args.beta == 0);
    Tag::ActivationFn activate;
    assert(activate(-3.f) == 0.f && activate(4.f) == 4.f);
}
