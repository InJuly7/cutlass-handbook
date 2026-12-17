/* demo-meta
{
  "id": "cute.arch.gmma_n64",
  "learned": false,
  "title": "MMA_64x64x32_F32E4M3E4M3_SS_TN · 每线程的累加器数量",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_64x64x32_F32E4M3E4M3_SS_TN": "SM90 上由 4 个 warp 协作的 FP8 输入、FP32 累加操作类型."
  },
  "knowledge_points": [
    "该指令覆盖 64×64 个输出, 在 128 个线程之间分摊. 只检查类型."
  ],
  "prerequisites": [
    "cute.atom.c_registers"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>

int main() {
    using Op = cute::SM90::GMMA::MMA_64x64x32_F32E4M3E4M3_SS_TN<>;
    static_assert(std::extent_v<Op::CRegisters> == 64 * 64 / 128);
}
