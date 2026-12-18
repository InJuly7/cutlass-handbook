/* demo-meta
{
  "id": "cutlass.gemm.warp.mma_simt_policy_member",
  "learned": false,
  "title": "MmaSimt::Policy · 读取实际分派给每个 lane 的策略",
  "standard": "c++17",
  "section": "cutlass/gemm/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaSimt::Policy": "读取实际分派给每个 lane 的策略"
  },
  "knowledge_points": [
    "校验 SIMT warp 保留传入的 4×8 线程排列，每个 lane 的乘加 tile 为 4×4×1。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_simt"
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
    using Plan = typename MmaSimt::Policy;
    static_assert(std::is_same_v<Plan, ThreadPlan>);
    static_assert(Plan::WarpShape::kRow == 4 && Plan::WarpShape::kColumn == 8);
    static_assert(Plan::LaneMmaShape::kM == 4 && Plan::LaneMmaShape::kN == 4 && Plan::LaneMmaShape::kK == 1);
}
