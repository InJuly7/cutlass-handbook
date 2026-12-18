/* demo-meta
{
  "id": "cutlass.gemm.v2.default_mma_iterator_b",
  "learned": false,
  "title": "DefaultMma::IteratorB · 从默认 MMA 配置读取全局 B 迭代器",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultMma::IteratorB": "从架构、布局和对齐参数生成的默认配置公开 B 输入迭代器。"
  },
  "knowledge_points": [
    "SM80 FP16 配置使用每次八个元素的 B 访问，并核对输入迭代器的 TensorCoord 类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma",
    "cutlass.layout.matrix_coord"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma.h>

using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 128, 32>;
using Warp = cutlass::gemm::GemmShape<64, 64, 32>;
using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
using Half = cutlass::half_t;

using DefaultMma = cutlass::gemm::threadblock::DefaultMma<
    Half, Row, 8, Half, Col, 8, float, Row, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, Block, Warp, Instruction, 3, cutlass::arch::OpMultiplyAdd>;

int main() {
    using Input = typename DefaultMma::IteratorB;
    static_assert(Input::AccessType::kElements == 8);
    static_assert(std::is_same_v<typename Input::TensorCoord, cutlass::MatrixCoord>);
}
