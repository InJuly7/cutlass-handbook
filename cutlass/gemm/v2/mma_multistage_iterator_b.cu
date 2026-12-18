/* demo-meta
{
  "id": "cutlass.gemm.v2.mma_multistage_iterator_b",
  "learned": false,
  "title": "MmaMultistage::IteratorB · 取得 CTA 主循环的全局 B 输入迭代器",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaMultistage::IteratorB": "主循环公开构造时传入的全局 B 输入迭代器类型。"
  },
  "knowledge_points": [
    "核对默认配置选出的 B 迭代器与实际主循环公开的类型一致，以及 B 的元素类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.mma_multistage",
    "cutlass.gemm.v2.default_mma_iterator_b",
    "cutlass.gemm.v2.mma_pipelined_iterator_b"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma.h>
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;

using Block = cutlass::gemm::GemmShape<128,128,32>;
using Warp = cutlass::gemm::GemmShape<64,64,32>;
using Inst = cutlass::gemm::GemmShape<16,8,16>;
using H = cutlass::half_t;
using Config = cutlass::gemm::threadblock::DefaultMma<
    H,Row,8,H,Col,8,float,Row,cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,Block,Warp,Inst,3,cutlass::arch::OpMultiplyAdd>;

int main() {
    using MmaMultistage = Config::ThreadblockMma;
    using Input = typename MmaMultistage::IteratorB;
    static_assert(std::is_same_v<Input, typename Config::IteratorB>);
    static_assert(std::is_same_v<typename Input::Element, H>);
}
