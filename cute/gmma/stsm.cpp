/* demo-meta
{
  "id": "cute.gmma.stsm",
  "learned": false,
  "title": "SM90_U32x4_STSM_N · 从寄存器向共享内存存储矩阵",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "SM90_U32x4_STSM_N": "描述以非转置方式写入共享内存的矩阵存储指令."
  },
  "knowledge_points": [
    "每线程提供 4 个 32 位字, 对应一个 128 位目标访问. 只检查类型."
  ],
  "prerequisites": [
    "cute.arch.s_registers",
    "cute.atom.d_registers"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm90.hpp>

using namespace cute;

int main() {
    using Op = SM90_U32x4_STSM_N;
    static_assert(std::extent_v<Op::SRegisters> == 4);
    static_assert(sizeof(Op::SRegisters) == 16);
    static_assert(sizeof(Op::DRegisters) == 16);
}
