/* demo-meta
{
  "id": "cute.atom.sm80_mma",
  "learned": false,
  "title": "SM80_16x8x16_F16F16F16F16_TN · 识别单个 warp 的乘加指令",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "SM80_16x8x16_F16F16F16F16_TN": "描述一个 warp 共同执行的半精度矩阵乘加操作"
  },
  "knowledge_points": [
    "名称中的 16×8×16 对应 M,N,K. 本例只检查操作类型, 不执行设备指令."
  ],
  "prerequisites": [
    "cutlass.numeric.half_t"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

int main() {
    using Op = SM80_16x8x16_F16F16F16F16_TN;
    static_assert(std::is_empty_v<Op>);
}
