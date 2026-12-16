/* demo-meta
{
  "id": "cute.gmma.ss_half",
  "learned": false,
  "title": "SM90_64x64x16_F16F16F16_SS · 半精度输出的寄存器打包",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "SM90_64x64x16_F16F16F16_SS": "描述两个共享内存输入以及半精度累加的 Hopper 矩阵乘加指令."
  },
  "knowledge_points": [
    "一组覆盖 4096 个输出, 128 线程各有 32 个 half, 打包到每线程 16 个 32 位字. 只检查类型."
  ],
  "prerequisites": [
    "cute.gmma.ss_64"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

int main() {
    constexpr auto k = GMMA::Major::K;
    using Op = SM90_64x64x16_F16F16F16_SS<k,k>;
    static_assert(sizeof(Op::CRegisters) == 32 * sizeof(cutlass::half_t));
    static_assert(std::extent_v<Op::CRegisters> == 16);
}
