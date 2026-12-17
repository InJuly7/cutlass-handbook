/* demo-meta
{
  "id": "cutlass.epilogue.lin_comb_elt_act_block_scale_factor",
  "learned": false,
  "title": "LinCombEltActBlockScaleFactor · 为激活输出选择块缩放配置",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinCombEltActBlockScaleFactor": "为激活输出选择块缩放配置"
  },
  "knowledge_points": [
    "同时核对 ReLU 与块缩放两个能力位, 以及每 16 个输出一组的缩放向量宽度."
  ],
  "prerequisites": [
    "cutlass.epilogue.lin_comb_elt_act",
    "cutlass.epilogue.lin_comb_block_scale_factor",
    "cutlass.numeric.float_ue4m3_t"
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
    using Tag = fusion::LinCombEltActBlockScaleFactor<cutlass::epilogue::thread::ReLU, 16, cutlass::float_e2m1_t, float, cutlass::float_ue4m3_t>;
    static_assert(Tag::IsBlockScaleSupported && Tag::IsEltActSupported);
    static_assert(Tag::SFVecSize == 16);
    static_assert(std::is_same_v<Tag::ElementBlockScaleFactor, cutlass::float_ue4m3_t>);
}
