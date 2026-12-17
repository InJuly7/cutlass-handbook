/* demo-meta
{
  "id": "cutlass.epilogue.fusion_callbacks_traits",
  "learned": false,
  "title": "FusionCallbacksTraits · 提取融合回调对应的操作和 tile",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FusionCallbacksTraits": "提取融合回调对应的操作和 tile"
  },
  "knowledge_points": [
    "有标签的回调能提取原始运算和 CTA tile. 直接给出的自定义叶节点回退到通用 FusionOperation 元数据."
  ],
  "prerequisites": [
    "cutlass.epilogue.fusion_operation",
    "cutlass.epilogue.fusion_callbacks",
    "cutlass.epilogue.acc_fetch"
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

    using Linear = fusion::LinearCombination<float, float>;
    using Wrapped = fusion::FusionCallbacks<Dispatch, Linear, Tile, Subtile>;
    using Extract = fusion::FusionCallbacksTraits<Wrapped>;
    using Direct = fusion::FusionCallbacksTraits<fusion::Sm90AccFetch>;
    static_assert(std::is_same_v<Extract::Operation, Linear>);
    static_assert(std::is_same_v<Extract::CtaTile_MNK, Tile>);
    static_assert(std::is_same_v<Extract::ElementCompute, float>);
    static_assert(std::is_same_v<Direct::Operation, fusion::FusionOperation>);
    static_assert(std::is_same_v<Direct::DispatchPolicy, void>);
}
