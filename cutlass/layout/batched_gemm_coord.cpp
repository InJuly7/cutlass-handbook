/* demo-meta
{
  "id": "cutlass.layout.batched_gemm_coord",
  "learned": false,
  "title": "BatchedGemmCoord · 给 GEMM 坐标附加批次维",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "BatchedGemmCoord": "以一个四维坐标保存 M、N、K 和批次，mnk() 提取前三个分量。"
  },
  "knowledge_points": [
    "用不同的数值验证四个访问器和 mnk() 返回的维度顺序。"
  ],
  "prerequisites": [
    "cutlass.layout.gemm_coord"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm_coord.h>

int main() {
    const cutlass::gemm::BatchedGemmCoord problem{17, 31, 47, 5};
    assert(problem.m() == 17 && problem.n() == 31 && problem.k() == 47);
    assert(problem.batch() == 5);
    const auto mnk = problem.mnk();
    assert(mnk[0] == 17 && mnk[1] == 31 && mnk[2] == 47);
}
