/* demo-meta
{
  "id": "cutlass.layout.volta_tensor_op_multiplicand_congruous",
  "learned": false,
  "title": "VoltaTensorOpMultiplicandCongruous · 把乘数坐标映射到交错共享内存",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "VoltaTensorOpMultiplicandCongruous": "将 pitch-linear 的连续轴、跨距轴映射到物理元素偏移。"
  },
  "knowledge_points": [
    "对 64×64 的坐标检查完整双射及连续 8 元素的向量访问，核对代表坐标的偏移。"
  ],
  "prerequisites": [
    "cutlass.layout.pitch_linear_coord"
  ]
}
*/
#include <array>
#include <cassert>
#include <cutlass/layout/tensor_op_multiplicand_sm70.h>

using Layout = cutlass::layout::VoltaTensorOpMultiplicandCongruous<16>;

int main() {
    const auto layout = Layout::packed({64, 64});
    std::array<bool, 64 * 64> occupied{};
    assert(layout.capacity({64, 64}) == int(occupied.size()));
    assert(layout({8, 0}) == 32 && layout({0, 1}) == 8);
    assert(layout({16, 0}) == 72);
    for (int s = 0; s < 64; ++s) {
        for (int c = 0; c < 64; ++c) {
            const auto address = layout({c, s});
            assert(address >= 0 && address < int(occupied.size()));
            assert(!occupied[address]);
            occupied[address] = true;
            assert(address == layout({c - c % 8, s}) + c % 8);
        }
    }
}
