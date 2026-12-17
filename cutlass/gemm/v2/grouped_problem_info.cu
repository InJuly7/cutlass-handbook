/* demo-meta
{
  "id": "cutlass.gemm.v2.grouped_problem_info",
  "learned": false,
  "title": "ProblemInfo · 记录主机预计算的组编号和该组首个 tile",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ProblemInfo": "记录主机预计算的组编号和该组首个 tile"
  },
  "knowledge_points": [
    "对照显式构造的问题信息和默认的空预取项，核对全局 tile 序号减去组起点得到组内编号。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.base_grouped_problem_visitor",
    "cutlass.gemm.v2.grouped_problem_size_helper",
    "cutlass.gemm.gemm_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/gemm_grouped_problem_visitor.h>

using Tile = cutlass::gemm::GemmShape<32, 64, 8>;
using Geometry = cutlass::gemm::kernel::detail::GemmGroupedProblemSizeHelper<Tile, false>;

using Base = cutlass::gemm::kernel::BaseGroupedProblemVisitor<Geometry, Tile>;

int main() {
    Base::ProblemInfo empty;
    assert(empty.problem_idx == Base::ProblemInfo::kNoPrefetchEntry);
    assert(empty.problem_start == Base::ProblemInfo::kNoPrefetchEntry);
    Base::ProblemInfo second(1, 6);
    assert(second.problem_idx == 1);
    assert(8 - second.problem_start == 2);
}
