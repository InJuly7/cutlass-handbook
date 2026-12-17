/* demo-meta
{
  "id": "cutlass.gemm.v2.default_mma_core_smem_iterator_b",
  "learned": false,
  "title": "DefaultMmaCore::SmemIteratorB · 取出写入共享内存的 B 迭代器",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultMmaCore::SmemIteratorB": "取得经典 GEMM 配置选定的、用于把 B tile 写入共享内存的迭代器类型。"
  },
  "knowledge_points": [
    "两级和三级配置都保留 FP16 元素与各自的 B 共享内存布局，覆盖大小为 K×N 的 64×64 分块。"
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
constexpr bool b_iterator() {
    using Iterator = typename DefaultMmaCore::SmemIteratorB;
    return std::is_same_v<typename Iterator::Layout, typename DefaultMmaCore::SmemLayoutB> &&
           std::is_same_v<typename Iterator::Element, Half> &&
           Iterator::Shape::kRow == Block::kK &&
           Iterator::Shape::kColumn == Block::kN;
}

int main() {
    using Turing = Core<TuringInstruction, 2>;
    using Ampere = Core<AmpereInstruction, 3>;
    static_assert(b_iterator<Turing>() && b_iterator<Ampere>());
}
