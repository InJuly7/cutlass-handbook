/* demo-meta
{
  "id": "cutlass.gemm.op_class_sparse_tensor_op",
  "learned": false,
  "title": "OpClassSparseTensorOp · 选择结构化稀疏 Tensor Core 操作类别",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "primitives": {
    "OpClassSparseTensorOp": "用类型标签向构建器指定结构化稀疏主循环，模板配置决定具体架构和指令。"
  },
  "lesson": "primitive",
  "knowledge_points": [
    "以编译期重载核对稀疏操作标签与普通 TensorOp 标签可分别进行类型分派。"
  ],
  "prerequisites": [
    "cutlass.gemm.tensor_op"
  ]
}
*/
#include <type_traits>
#include <cutlass/arch/mma.h>

template<class OperatorClass>
constexpr bool structured_sparse(OperatorClass) {
    return false;
}

constexpr bool structured_sparse(cutlass::arch::OpClassSparseTensorOp) {
    return true;
}

int main() {
    using Sparse = cutlass::arch::OpClassSparseTensorOp;
    static_assert(std::is_empty_v<Sparse>);
    static_assert(structured_sparse(Sparse{}));
    static_assert(!structured_sparse(cutlass::arch::OpClassTensorOp{}));
}
