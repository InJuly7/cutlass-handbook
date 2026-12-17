/* demo-meta
{
  "id": "cutlass.layout.gemm_coord",
  "learned": false,
  "title": "GemmCoord · 读取三个维度",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "GemmCoord": "保存 M, N, K 三个整数, 通过 m(), n(), k() 分别读取"
  },
  "knowledge_points": [
    "构造 (4,3,2) 后, m() 为 4, n() 为 3, k() 为 2. 同一类型也可表示块坐标."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>

using cutlass::gemm::GemmCoord;

int main() {
    GemmCoord shape(4, 3, 2);
    assert(shape.m() == 4);
    assert(shape.n() == 3);
    assert(shape.k() == 2);
}
