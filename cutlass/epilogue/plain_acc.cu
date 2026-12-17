/* demo-meta
{
  "id": "cutlass.epilogue.plain_acc",
  "learned": false,
  "title": "PlainAcc · 直接输出累加器",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PlainAcc": "直接输出累加器"
  },
  "knowledge_points": [
    "SM90 的 PlainAcc 参数结构为空. 以静态断言核对没有缩放与 C 输入, 输出类型按标签确定."
  ],
  "prerequisites": [
    "cutlass.epilogue.fusion_callbacks",
    "cutlass.numeric.half_t"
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

    using Tag = fusion::PlainAcc<cutlass::half_t, float>;
    using Callbacks = fusion::FusionCallbacks<Dispatch, Tag, Tile, Subtile>;
    static_assert(std::is_same_v<Tag::ElementOutput, cutlass::half_t>);
    static_assert(!Tag::IsSourceSupported);
    static_assert(std::is_empty_v<typename Callbacks::Arguments>);
}
