/* demo-meta
{
  "id": "cutlass.layout.no_permute",
  "learned": false,
  "title": "NoPermute · 用标记保留基础矩阵寻址",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "NoPermute": "用标记保留基础矩阵寻址"
  },
  "knowledge_points": [
    "模板收到 NoPermute 时直接使用行主序步长。两处坐标按原始行距得到不同偏移。"
  ],
  "prerequisites": [
    "cutlass.layout.row_major",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/layout/matrix.h>
#include <cutlass/layout/permute.h>

template <class Policy>
int row_offset(cutlass::MatrixCoord coordinate) {
    if constexpr (std::is_same_v<Policy, cutlass::layout::NoPermute>) {
        return cutlass::layout::RowMajor(7)(coordinate);
    } else {
        return Policy({4, 6}, 7)(coordinate);
    }
}

int main() {
    assert(row_offset<cutlass::layout::NoPermute>({0, 5}) == 5);
    assert(row_offset<cutlass::layout::NoPermute>({3, 2}) == 23);
}
