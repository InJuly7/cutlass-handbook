/* demo-meta
{
  "id": "cutlass.reference.tensor_fill_random_ell_idx",
  "learned": false,
  "title": "cutlass::reference::host::TensorFillRandomEllIdx · 生成 ELL 块位置表",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reference::host::TensorFillRandomEllIdx": "为每行生成严格递增的有效块列索引，达到最后一列后用 -1 标记空槽。"
  },
  "knowledge_points": [
    "为两行各生成四个槽。每行有效索引在 0 到 2 内，后续槽全部为 -1。"
  ],
  "prerequisites": [
    "cutlass.layout.tensor_view",
    "cutlass.layout.row_major",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/util/reference/host/tensor_fill.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    int values[8]{};
    cutlass::TensorView<int, Row> indices(values, Row(4), cutlass::MatrixCoord(2, 4));
    cutlass::reference::host::TensorFillRandomEllIdx(indices, 17, 2, 4, 3);

    for (int row = 0; row < 2; ++row) {
        int previous = -1;
        bool padding = false;
        assert(values[row * 4] >= 0);
        for (int slot = 0; slot < 4; ++slot) {
            int index = values[row * 4 + slot];
            if (index == -1) {
                padding = true;
            } else {
                assert(!padding && index > previous && index < 3);
                previous = index;
            }
        }
        assert(padding);
    }
}
