/* demo-meta
{
  "id": "cutlass.gemm.v2.mma_multistage_smem_iterator_a",
  "learned": false,
  "title": "MmaMultistage::SmemIteratorA · 取得多阶段流水线的共享 A 迭代器",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaMultistage::SmemIteratorA": "取得多阶段流水线的共享 A 迭代器"
  },
  "knowledge_points": [
    "验证三级主循环保留配置传入的共享 A 写入迭代器，且分块仍覆盖 M×K。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_mma_core",
    "cutlass.gemm.v2.default_mma_core_smem_iterator_a",
    "cutlass.gemm.v2.mma_multistage"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma.h>

using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 64, 64>;
using Warp = cutlass::gemm::GemmShape<64, 32, 32>;
using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
using OpClass = cutlass::arch::OpClassTensorOp;
using Math = cutlass::arch::OpMultiplyAdd;

template<int align_a>
using Config = cutlass::gemm::threadblock::DefaultMma<
    Half, Row, align_a, Half, Col, 8, float, Row, OpClass,
    cutlass::arch::Sm80, Block, Warp, Instruction, 3, Math>;

template<class MmaMultistage, class DefaultMmaCore>
constexpr bool a_iterator() {
    using Iterator = typename MmaMultistage::SmemIteratorA;
    using Expected = typename DefaultMmaCore::SmemIteratorA;
    return std::is_same_v<Iterator, Expected> &&
           Iterator::Shape::kRow == Block::kM && Iterator::Shape::kColumn == Block::kK;
}

int main() {
    using Selected = Config<8>;
    static_assert(a_iterator<Selected::ThreadblockMma, Selected::MmaCore>());
}
