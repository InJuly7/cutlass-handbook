/* demo-meta
{
  "id": "cutlass.epilogue.fusion_callbacks_element_compute",
  "learned": false,
  "title": "FusionCallbacksTraits::ElementCompute · 读取回调声明的计算类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FusionCallbacksTraits::ElementCompute": "提取融合操作声明的计算类型"
  },
  "knowledge_points": [
    "用一个计算类型为 float 的融合操作和一个直接 visitor 检查 trait. 有融合操作标签时返回 float, 直接 visitor 返回 void."
  ],
  "prerequisites": [
    "cutlass.epilogue.fusion_callbacks_traits",
    "cutlass.epilogue.fusion_linear_combination",
    "cute.layout.shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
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
    using FusionCallbacksTraits = fusion::FusionCallbacksTraits<Wrapped>;
    using Direct = fusion::FusionCallbacksTraits<fusion::Sm90AccFetch>;
    static_assert(std::is_same_v<FusionCallbacksTraits::ElementCompute, float>);
    static_assert(std::is_void_v<Direct::ElementCompute>);
}
