/* demo-meta
{
  "id": "cutlass.layout.tensor_view_write",
  "learned": false,
  "title": "cutlass::TensorViewWrite · 按逻辑坐标导出张量",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::TensorViewWrite": "将 TensorView 的逻辑元素按各轴分隔写入流, 可配合宿主机张量导出调试数据."
  },
  "knowledge_points": [
    "两行的实际跨度为 3, 验证输出只包含每行的两个有效元素."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_view",
    "cutlass.layout.row_major"
  ]
}
*/
#include <cassert>
#include <sstream>
#include <cutlass/util/tensor_view_io.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    int storage[] = {1, 2, 99, 3, 4, 99};
    cutlass::TensorView<int, Row> view(storage, Row(3), {2, 2});
    std::ostringstream out;
    cutlass::TensorViewWrite(out, view);
    assert(out.str() == "1, 2,\n3, 4");
}
