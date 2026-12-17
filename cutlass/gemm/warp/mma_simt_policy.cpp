/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt_policy",
  "learned": false,
  "title": "MmaSimtPolicy · 给 warp 内的 SIMT 运算配置 lane 网格",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "MmaSimtPolicy": "给 warp 内的 SIMT 运算配置 lane 网格"
  },
  "knowledge_points": [
    "把 32 个 lane 安排成 4×8 并采用两行交错，核对代表坐标的 lane 编号。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.layout.matrix_shape",
    "cutlass.layout.rowmajorinterleaved"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/matrix_shape.h>
#include <cutlass/gemm/warp/mma_simt_policy.h>

int main() {
    using Policy = cutlass::gemm::warp::MmaSimtPolicy<
        cutlass::MatrixShape<4, 8>, cutlass::layout::RowMajorInterleaved<2>,
        cutlass::gemm::GemmShape<4, 4, 1>>;
    auto lane_layout = Policy::get_lane_layout();
    assert(lane_layout({0, 0}) == 0 && lane_layout({1, 0}) == 1);
    assert(lane_layout({0, 1}) == 2 && lane_layout({2, 0}) == 16);
    static_assert(Policy::LaneMmaShape::kM == 4 && Policy::LaneMmaShape::kN == 4);
}
