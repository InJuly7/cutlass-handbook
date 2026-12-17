/* demo-meta
{
  "id": "cutlass.reference.sf_strategy",
  "learned": false,
  "title": "SfStrategy · 选择是否生成输出缩放因子",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SfStrategy": "参考尾处理用 SfDGen 选择生成输出缩放因子, None 选择直接写出结果."
  },
  "knowledge_points": [
    "核对同一类块缩放参考参数可在编译期选择 None 或 SfDGen, 并保留缩放向量宽度."
  ],
  "prerequisites": [
    "cutlass.reference.gett_block_scaling_epilogue_params"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/util/reference/host/gett.hpp>

namespace Ref = cutlass::reference::host;
using View = decltype(cute::make_tensor(static_cast<float*>(nullptr),
    cute::make_layout(cute::make_shape(cute::_16{}, cute::_1{}, cute::_1{}))));

template<Ref::SfStrategy mode>
using Config = Ref::GettBlockScalingEpilogueParams<float, float, float, View, View, View,
                                                  cute::_16, mode>;
int main() {
    using Mode = Ref::SfStrategy;
    using Plain = Config<Mode::None>;
    using Generate = Config<Mode::SfDGen>;
    static_assert(Plain::SfGenStrategy == Mode::None);
    static_assert(Generate::SfGenStrategy == Mode::SfDGen);
    static_assert(Generate::SFD_VectorSize::value == 16);
}
