/* demo-meta
{
  "id": "cute.arch.gmma_fma",
  "learned": false,
  "title": "fma · 验证寄存器展开后的签名",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "fma": "一次矩阵乘加指令的入口, 此处只在 decltype 中检查参数类型"
  },
  "knowledge_points": [
    "MMA 的 CRegisters 是每线程的输出数组, 64*N 个元素分给 128 个线程",
    "make_index_sequence 把数组下标展开成 fma 所需的独立引用"
  ],
  "prerequisites": [
    "cute.atom.c_registers",
    "cute.arch.scale_out",
    "cute.arch.gmma_n8",
    "cute.arch.gmma_n64"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <utility>
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>

using namespace cute::SM90::GMMA;

template<class Op, int N, size_t... I>
void verify(std::index_sequence<I...>) {
    typename Op::CRegisters acc{};
    static_assert(std::extent_v<decltype(acc)> == 64*N/128);
    static_assert(sizeof...(I) == N/2);
    using Result = decltype(Op::fma(uint64_t{}, uint64_t{}, acc[I]..., ScaleOut::Zero));
    static_assert(std::is_void_v<Result>);
}

int main() {
    verify<MMA_64x8x32_F32E4M3E4M3_SS_TN<>, 8>(std::make_index_sequence<4>{});
    verify<MMA_64x64x32_F32E4M3E4M3_SS_TN<>, 64>(std::make_index_sequence<32>{});
}
