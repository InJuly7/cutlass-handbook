/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt_iterator_b",
  "learned": false,
  "title": "MmaSimt::IteratorB · 读取 SIMT warp 的 B 输入迭代器",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaSimt::IteratorB": "读取 SIMT warp 的 B 输入迭代器"
  },
  "knowledge_points": [
    "用 16×32×8 的 warp tile 核对每 lane 一次取得四个 FP32 输入，与 ThreadPlan 的列分片一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_simt_policy_member",
    "cutlass.gemm.warp.mma_simt_tile_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/mma_simt.h>
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = cutlass::gemm::GemmShape<16,32,8>;
using ThreadPlan = cutlass::gemm::warp::MmaSimtPolicy<
    cutlass::MatrixShape<4,8>,cutlass::layout::RowMajorInterleaved<2>,cutlass::gemm::GemmShape<4,4,1>>;
using MmaSimt = cutlass::gemm::warp::MmaSimt<Tile,float,Row,float,Col,float,Row,ThreadPlan>;

int main() {
    using Input = typename MmaSimt::IteratorB;
    static_assert(std::is_same_v<typename Input::Fragment, typename MmaSimt::FragmentB>);
    static_assert(std::is_same_v<typename Input::Element, float>);
    static_assert(Input::Fragment::kElements == 4);
}
