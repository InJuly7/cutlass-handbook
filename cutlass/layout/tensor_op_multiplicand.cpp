/* demo-meta
{
  "id": "cutlass.layout.tensor_op_multiplicand",
  "learned": false,
  "title": "TensorOpMultiplicand · 用异或重排共享内存的向量槽",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorOpMultiplicand": "在一个 64×8 FP16 共享内存分块内，以所在行对连续方向的 128 位向量编号做异或。"
  },
  "knowledge_points": [
    "核对 512 个元素的偏移和一一映射。一个向量内的 8 个半精度元素保持相邻。"
  ],
  "prerequisites": [
    "cutlass.layout.pitch_linear_coord"
  ]
}
*/
#include <array>
#include <cassert>
#include <cutlass/layout/tensor_op_multiplicand_sm75.h>

int main() {
    using Layout = cutlass::layout::TensorOpMultiplicand<16, 64>;
    const auto layout = Layout::packed(cutlass::PitchLinearCoord{64, 8});
    std::array<bool, 64 * 8> visited{};
    for (int s = 0; s < 8; ++s) {
        for (int c = 0; c < 64; ++c) {
            const auto offset = layout(cutlass::PitchLinearCoord{c, s});
            const int expected = s * 64 + ((c / 8) ^ s) * 8 + c % 8;
            assert(offset == expected && !visited[offset]);
            visited[offset] = true;
        }
    }
    for (bool used : visited) assert(used);
}
