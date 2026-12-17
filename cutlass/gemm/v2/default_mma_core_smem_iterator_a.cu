/* demo-meta
{
  "id": "cutlass.gemm.v2.default_mma_core_smem_iterator_a",
  "learned": false,
  "title": "DefaultMmaCore::SmemIteratorA · 取得共享内存写入的 A 迭代器",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultMmaCore::SmemIteratorA": "取得共享内存写入的 A 迭代器"
  },
  "knowledge_points": [
    "核对两级和三级配置中 A 迭代器的元素类型、共享内存布局和 M×K 分块。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_core"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma_core_sm75.h>
#include <cutlass/gemm/threadblock/default_mma_core_sm80.h>

using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 64, 64>;
using Warp = cutlass::gemm::GemmShape<64, 32, 32>;
using TuringInstruction = cutlass::gemm::GemmShape<16, 8, 8>;
using AmpereInstruction = cutlass::gemm::GemmShape<16, 8, 16>;

template<class Instruction, int stages>
using Core = cutlass::gemm::threadblock::DefaultMmaCore<
    Block, Warp, Instruction, Half, Row, Half, Col, float, Row,
    cutlass::arch::OpClassTensorOp, stages>;

template<class DefaultMmaCore>
constexpr bool a_iterator() {
    using Iterator = typename DefaultMmaCore::SmemIteratorA;
    return std::is_same_v<typename Iterator::Layout, typename DefaultMmaCore::SmemLayoutA> &&
           std::is_same_v<typename Iterator::Element, Half> &&
           Iterator::Shape::kRow == Block::kM &&
           Iterator::Shape::kColumn == Block::kK;
}

int main() {
    using Turing = Core<TuringInstruction, 2>;
    using Ampere = Core<AmpereInstruction, 3>;
    static_assert(a_iterator<Turing>() && a_iterator<Ampere>());
}
