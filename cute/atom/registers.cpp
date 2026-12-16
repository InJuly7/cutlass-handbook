/* demo-meta
{
  "id": "cute.atom.registers",
  "learned": false,
  "title": "为什么每个 lane 输出 4 个 half 却只传 2 个寄存器?",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "tags": [
    "lei",
    "registers"
  ],
  "knowledge_points": [
    "SM80 的 16x8x16 FP16 MMA 用 ARegisters 和 BRegisters 表示每个 lane 打包的输入",
    "CRegisters 与 DRegisters 各用两个 32 位字, 对照 fma 参数顺序核算整个 warp 的元素数"
  ],
  "prerequisites": [
    "cute.atom.mma"
  ],
  "references": [
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_mma_benchmark/cute_mma_benchmark_sm80.cu#L24-L27",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_mma_benchmark/cute_mma_benchmark_sm80.cu#L54-L60"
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
