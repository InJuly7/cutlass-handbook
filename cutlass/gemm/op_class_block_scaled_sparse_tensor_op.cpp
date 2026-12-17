/* demo-meta
{
  "id": "cutlass.gemm.op_class_block_scaled_sparse_tensor_op",
  "learned": false,
  "title": "OpClassBlockScaledSparseTensorOp · 选择带块尺度的稀疏 Tensor Core 操作类别",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "primitives": {
    "OpClassBlockScaledSparseTensorOp": "用类型标签选择同时使用结构化稀疏元数据和输入块尺度的主循环类别。"
  },
  "lesson": "primitive",
  "knowledge_points": [
    "用编译期重载区分稀疏带尺度、稀疏和带尺度三个操作类别。"
  ],
  "prerequisites": [
    "cutlass.gemm.op_class_sparse_tensor_op",
    "cutlass.gemm.block_scaled_tensor_op"
  ]
}
*/
#include <type_traits>
#include <cutlass/arch/mma.h>

template<class OperatorClass>
constexpr bool needs_sparse_metadata_and_scales(OperatorClass) {
    return false;
}

constexpr bool needs_sparse_metadata_and_scales(cutlass::arch::OpClassBlockScaledSparseTensorOp) {
    return true;
}

int main() {
    using SparseScaled = cutlass::arch::OpClassBlockScaledSparseTensorOp;
    static_assert(std::is_empty_v<SparseScaled>);
    static_assert(needs_sparse_metadata_and_scales(SparseScaled{}));
    static_assert(!needs_sparse_metadata_and_scales(cutlass::arch::OpClassSparseTensorOp{}));
    static_assert(!needs_sparse_metadata_and_scales(cutlass::arch::OpClassBlockScaledTensorOp{}));
}
