/* demo-meta
{
  "id": "cutlass.reference.tensor_foreach_lambda",
  "learned": false,
  "title": "cutlass::reference::host::TensorForEachLambda · 遍历张量的逻辑坐标",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reference::host::TensorForEachLambda": "按给定 extent 调用 lambda，坐标的最后一维变化最快。"
  },
  "knowledge_points": [
    "遍历 2×3 坐标，用访问顺序核对六个逻辑位置。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cutlass/matrix_coord.h>
#include <cutlass/util/reference/host/tensor_foreach.h>

int main() {
    int used = 0;
    int trace[6]{};
    cutlass::reference::host::TensorForEachLambda(cutlass::MatrixCoord(2, 3),
        [&](auto const& xy) {
            assert(used < 6);
            trace[used++] = 10 * xy[0] + xy[1];
        });
    int expected[]{0, 1, 2, 10, 11, 12};
    assert(used == 6);
    for (int i = 0; i < used; ++i)
        assert(trace[i] == expected[i]);
}
