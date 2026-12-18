/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt_policy_warp_shape",
  "learned": false,
  "title": "MmaSimtPolicy::WarpShape · 读取 SIMT 的 lane 排布",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaSimtPolicy::WarpShape": "读取 SIMT 的 lane 排布"
  },
  "knowledge_points": [
    "对比两种共 32 个 lane 的二维分工，WarpShape 是 lane 网格而不是 MNK tile。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_simt_policy_member"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/warp/mma_simt.h>
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = cutlass::gemm::GemmShape<16,32,8>;
using MmaSimtPolicy = cutlass::gemm::warp::MmaSimtPolicy<
    cutlass::MatrixShape<4,8>,cutlass::layout::RowMajorInterleaved<2>,cutlass::gemm::GemmShape<4,4,1>>;
using MmaSimt = cutlass::gemm::warp::MmaSimt<Tile,float,Row,float,Col,float,Row,MmaSimtPolicy>;

int main() {
    static_assert(std::is_same_v<typename MmaSimtPolicy::WarpShape,cutlass::MatrixShape<4,8>>);
    using Other=cutlass::gemm::warp::MmaSimtPolicy<
        cutlass::MatrixShape<8,4>,cutlass::layout::RowMajorInterleaved<1>,cutlass::gemm::GemmShape<4,4,1>>;
    static_assert(std::is_same_v<typename Other::WarpShape,cutlass::MatrixShape<8,4>>);
}
