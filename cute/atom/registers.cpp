/* demo-meta
{
  "id": "cute.atom.registers",
  "learned": false,
  "title": "ARegisters / BRegisters / CRegisters / DRegisters · 从类型读取每线程寄存器数",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "primitives": {
    "ARegisters": "单个线程提供的左输入寄存器数组",
    "BRegisters": "单个线程提供的右输入寄存器数组",
    "CRegisters": "累加输入的寄存器数组",
    "DRegisters": "结果寄存器数组"
  },
  "knowledge_points": [
    "SM80 的 16x8x16 FP16 MMA 用 ARegisters 和 BRegisters 表示每个 lane 打包的输入",
    "CRegisters 与 DRegisters 各用两个 32 位字, 对照 fma 参数顺序核算整个 warp 的元素数"
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

int main() {
    using Op = SM80_16x8x16_F16F16F16F16_TN;
    using H = cutlass::half_t;
    static_assert(std::extent_v<Op::ARegisters> == 4);
    static_assert(std::extent_v<Op::BRegisters> == 2);
    static_assert(std::extent_v<Op::CRegisters> == 2);
    static_assert(std::extent_v<Op::DRegisters> == 2);
    static_assert(sizeof(Op::ARegisters) * 32 == 16 * 16 * sizeof(H));
    static_assert(sizeof(Op::BRegisters) * 32 == 8 * 16 * sizeof(H));
    static_assert(sizeof(Op::CRegisters) * 32 == 16 * 8 * sizeof(H));
    static_assert(sizeof(Op::DRegisters) == sizeof(Op::CRegisters));
}
