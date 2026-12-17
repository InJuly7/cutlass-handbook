/* demo-meta
{
  "id": "cutlass.reference.tensor_fill_random_sparse_meta",
  "learned": false,
  "title": "TensorFillRandomSparseMeta · 生成结构化稀疏元数据",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorFillRandomSparseMeta": "填充 TensorView 中用于描述保留元素位置的稀疏元数据, 每个半字节存放一组模式."
  },
  "knowledge_points": [
    "分别检查 2:4 与 1:2 模式生成的编码集合, 并验证填充不覆盖 TensorView 的行尾空隙."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_view"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <cutlass/layout/matrix.h>
#include <cutlass/util/reference/host/tensor_fill.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    uint16_t raw[6]{0, 0, 0xffff, 0, 0, 0xffff};
    cutlass::TensorView<uint16_t, Row> metadata(raw, Row(3), {2, 2});
    for (int mode : {2, 4}) {
        cutlass::reference::host::TensorFillRandomSparseMeta(metadata, 17, mode);
        for (int row = 0; row < 2; ++row)
            for (int col = 0; col < 2; ++col)
                for (int bit = 0; bit < 16; bit += 4) {
                    auto code = (metadata.at({row, col}) >> bit) & 15;
                    if (mode == 2)
                        assert((code & 3) < (code >> 2));
                    else
                        assert(code == 4 || code == 14);
                }
        assert(raw[2] == 0xffff && raw[5] == 0xffff);
    }
}
