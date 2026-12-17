/* demo-meta
{
  "id": "cutlass.reference.tensor_fill_random_uniform",
  "learned": false,
  "title": "TensorFillRandomUniform · 在主机视图中填充均匀分布数据",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "TensorFillRandomUniform": "以给定种子生成有界随机值，只写入视图的逻辑坐标。可通过 bits 限制小数精度。"
  },
  "knowledge_points": [
    "用两个相同种子的有填充矩阵核对随机值范围、结果可重复以及行末填充保留。"
  ],
  "prerequisites": [
    "cutlass.layout.tensor_view"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/util/reference/host/tensor_fill.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    float first[8]{};
    float second[8]{};
    const cutlass::TensorView<float, Row> a(first, Row(4), {2, 3});
    const cutlass::TensorView<float, Row> b(second, Row(4), {2, 3});
    cutlass::reference::host::TensorFillRandomUniform(a, 2026, 1.0, 0.25);
    cutlass::reference::host::TensorFillRandomUniform(b, 2026, 1.0, 0.25);
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 3; ++col) {
            assert(a.at({row, col}) >= 0.25f && a.at({row, col}) <= 1.0f);
            assert(a.at({row, col}) == b.at({row, col}));
        }
        assert(first[4 * row + 3] == 0.0f && second[4 * row + 3] == 0.0f);
    }
}
