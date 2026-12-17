/* demo-meta
{
  "id": "cutlass.epilogue.scaled_acc",
  "learned": false,
  "title": "ScaledAcc · 给累加器乘上输出系数",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ScaledAcc": "给累加器乘上输出系数"
  },
  "knowledge_points": [
    "检查 alpha 默认值为 1, 验证可传入外部缩放值, 且该标签关闭了 C 输入."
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

    using Tag = fusion::ScaledAcc<float, float>;
    using Callbacks = fusion::FusionCallbacks<Dispatch, Tag, Tile, Subtile>;
    Callbacks::Arguments args{};
    assert(args.alpha == 1);
    float factor = 3.f;
    args.alpha_ptr = &factor;
    assert(*args.alpha_ptr == 3.f);
    static_assert(!Tag::IsSourceSupported);
}
