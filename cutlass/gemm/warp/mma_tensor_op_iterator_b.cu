/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_tensor_op_iterator_b",
  "learned": false,
  "title": "MmaTensorOp::IteratorB · 读取 TensorOp warp 的 B 输入迭代器",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaTensorOp::IteratorB": "读取 TensorOp warp 的 B 输入迭代器"
  },
  "knowledge_points": [
    "FP64 的 4×32 B tile 均分给 32 个 lane，迭代器片段与 warp MMA 的 B 片段相同，并核对元素类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_tensor_op_policy",
    "cutlass.gemm.warp.mma_tensor_op_multiplicand_tile_iterator_fragment"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/default_mma_tensor_op.h>
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = cutlass::gemm::GemmShape<32,32,4>;
using Inst = cutlass::gemm::GemmShape<8,8,4>;
using MmaTensorOp = cutlass::gemm::warp::DefaultMmaTensorOp<
    Tile,Inst,double,Row,double,Col,double,Row>::Type;

int main() {
    using Input = typename MmaTensorOp::IteratorB;
    static_assert(std::is_same_v<typename Input::Fragment, typename MmaTensorOp::FragmentB>);
    static_assert(std::is_same_v<typename Input::Element, double>);
    static_assert(Input::Fragment::kElements == 4);
}
