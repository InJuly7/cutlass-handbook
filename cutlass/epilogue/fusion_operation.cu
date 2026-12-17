/* demo-meta
{
  "id": "cutlass.epilogue.fusion_operation",
  "learned": false,
  "title": "FusionOperation · 描述尾处理运算能力的默认值",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FusionOperation": "描述尾处理运算能力的默认值"
  },
  "knowledge_points": [
    "验证默认元数据没有 C、辅助输出或缩放因子. 验证线性组合开启了 C 输入."
  ],
  "prerequisites": [
    "cutlass.epilogue.fusion_linear_combination"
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
    using Base = fusion::FusionOperation;
    using Linear = fusion::LinearCombination<float, float>;
    static_assert(!Base::IsSourceSupported && !Base::IsAuxOutSupported && !Base::IsBlockScaleSupported);
    static_assert(std::is_same_v<Base::ElementOutput, void>);
    static_assert(Linear::IsSourceSupported);
}
