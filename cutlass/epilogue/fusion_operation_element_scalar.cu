/* demo-meta
{
  "id": "cutlass.epilogue.fusion_operation_element_scalar",
  "learned": false,
  "title": "FusionOperation::ElementScalar · 读取无标量类型的默认元数据",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FusionOperation::ElementScalar": "用 void 表示默认融合操作元数据没有声明标量类型."
  },
  "knowledge_points": [
    "验证 FusionOperation 的 ElementScalar 为 void. 将 visitor 直接交给 FusionCallbacksTraits 时, 验证回退的操作类型仍暴露这个标记."
  ],
  "prerequisites": [
    "cutlass.epilogue.fusion_callbacks_traits"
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
    using Direct = fusion::FusionCallbacksTraits<fusion::Sm90AccFetch>;
    static_assert(std::is_void_v<FusionOperation::ElementScalar>);
    static_assert(std::is_same_v<Direct::Operation, FusionOperation>);
    static_assert(std::is_same_v<Direct::Operation::ElementScalar, FusionOperation::ElementScalar>);
}
