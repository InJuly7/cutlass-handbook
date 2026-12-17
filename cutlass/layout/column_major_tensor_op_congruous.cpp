/* demo-meta
{
  "id": "cutlass.layout.column_major_tensor_op_congruous",
  "learned": false,
  "title": "ColumnMajorTensorOpMultiplicandCongruous · 为 Tensor Core 的列主序输入建立共享内存地址映射",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "ColumnMajorTensorOpMultiplicandCongruous": "为 Tensor Core 的列主序输入建立共享内存地址映射"
  },
  "knowledge_points": [
    "在 64×8 tile 上核对地址一一对应，并确认映射会在 tile 内重排部分坐标。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/layout/tensor_op_multiplicand_sm75.h>

int main() {
    using Layout = cutlass::layout::ColumnMajorTensorOpMultiplicandCongruous<16, 64>;
    Layout layout = Layout::packed({64, 8});
    assert(layout.capacity({64, 8}) == 512);
    static_assert(Layout::kElementsPerAccess == 8);
    bool visited[512]{};
    bool permuted = false;
    for (int column = 0; column < 8; ++column) {
        for (int row = 0; row < 64; ++row) {
            auto offset = layout({row, column});
            assert(offset >= 0 && offset < 512 && !visited[offset]);
            visited[offset] = true;
            permuted |= offset != 64 * column + row;
        }
    }
    assert(permuted);
}
