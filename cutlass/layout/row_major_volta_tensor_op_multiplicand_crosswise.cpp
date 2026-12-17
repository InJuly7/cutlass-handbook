/* demo-meta
{
  "id": "cutlass.layout.row_major_volta_tensor_op_multiplicand_crosswise",
  "learned": false,
  "title": "RowMajorVoltaTensorOpMultiplicandCrosswise · 将行列坐标映射到 Volta 乘数的交错地址",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "RowMajorVoltaTensorOpMultiplicandCrosswise": "将行列坐标映射到 Volta 乘数的交错地址"
  },
  "knowledge_points": [
    "验证 64×64 的 FP16 逻辑坐标在 packed 缓冲区内一一映射，同时保留每个四元素向量的连续性。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <array>
#include <cassert>
#include <cutlass/layout/tensor_op_multiplicand_sm70.h>

using Layout = cutlass::layout::RowMajorVoltaTensorOpMultiplicandCrosswise<16, 32>;

int main() {
    Layout layout = Layout::packed({64, 64});
    std::array<bool, 64 * 64> occupied{};
    assert(layout.capacity({64, 64}) == int(occupied.size()));
    for (int row = 0; row < 64; ++row) {
        for (int col = 0; col < 64; ++col) {
            auto address = layout({row, col});
            assert(address >= 0 && address < int(occupied.size()));
            assert(!occupied[address]);
            occupied[address] = true;
            assert(address == layout({row, col - col % 4}) + col % 4);
        }
    }
}
