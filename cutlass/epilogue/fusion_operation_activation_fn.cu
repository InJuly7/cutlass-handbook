/* demo-meta
{
  "id": "cutlass.epilogue.fusion_operation_activation_fn",
  "learned": false,
  "title": "FusionOperation::ActivationFn · 读取默认激活类型",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FusionOperation::ActivationFn": "以 void 表示融合操作未声明逐元素激活类型."
  },
  "knowledge_points": [
    "验证默认类型为 void, 并检查只做缩放累加或线性组合的融合标签继承同一个类型."
  ],
  "prerequisites": [
    "cutlass.epilogue.fusion_operation",
    "cutlass.epilogue.scaled_acc",
    "cutlass.epilogue.fusion_linear_combination"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

namespace fusion = cutlass::epilogue::fusion;

int main() {
    using FusionOperation = fusion::FusionOperation;
    using Scaled = fusion::ScaledAcc<float, float>;
    using Linear = fusion::LinearCombination<float, float>;
    static_assert(std::is_void_v<FusionOperation::ActivationFn>);
    static_assert(std::is_same_v<Scaled::ActivationFn, FusionOperation::ActivationFn>);
    static_assert(std::is_same_v<Linear::ActivationFn, FusionOperation::ActivationFn>);
}
