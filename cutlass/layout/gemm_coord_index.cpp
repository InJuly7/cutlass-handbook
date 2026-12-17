/* demo-meta
{
  "id": "cutlass.layout.gemm_coord_index",
  "learned": false,
  "title": "GemmCoord::Index · 以构造参数的类型传入 MNK",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "GemmCoord::Index": "以构造参数的类型传入 MNK"
  },
  "knowledge_points": [
    "将三个整数分别转成 Index，并核对 M、N、K 的构造顺序。"
  ],
  "prerequisites": [
    "cutlass.layout.gemm_coord"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cutlass/gemm_coord.h>

int main() {
    using GemmCoord = cutlass::gemm::GemmCoord;
    using Index = GemmCoord::Index;
    static_assert(std::is_same_v<Index, int>);
    const GemmCoord problem(Index{13}, Index{29}, Index{7});
    assert(problem.m() == 13 && problem.n() == 29 && problem.k() == 7);
}
