/* demo-meta
{
  "id": "cute.gmma.fp8",
  "learned": false,
  "title": "从 N 推导每线程的 FP32 累加器",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "tags": [
    "DeepGEMM",
    "fp8"
  ],
  "knowledge_points": [
    "MMA 的 CRegisters 是每线程的输出数组, 64*N 个元素分给 128 个线程",
    "make_index_sequence 把数组下标展开成 fma 所需的独立引用"
  ],
  "prerequisites": [
    "cute.atom.mma"
  ],
  "references": [
    "https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/mma/sm90.cuh#L13-L45",
    "https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh#L297-L311"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>

using namespace cute::SM90::GMMA;

template<class Op, int N, size_t... I>
void verify(cute::index_sequence<I...>) {
    typename Op::CRegisters acc{};
    static_assert(std::extent_v<decltype(acc)> == 64*N/128);
    static_assert(sizeof...(I) == N/2);
    // 只验签名. 上游首轮 ScaleOut::Zero, 后续轮次 One 累加.
    using Result = decltype(Op::fma(uint64_t{}, uint64_t{}, acc[I]..., ScaleOut::Zero));
    static_assert(std::is_void_v<Result>);
}

int main() {
    verify<MMA_64x8x32_F32E4M3E4M3_SS_TN<>, 8>(cute::make_index_sequence<4>{});
    verify<MMA_64x64x32_F32E4M3E4M3_SS_TN<>, 64>(cute::make_index_sequence<32>{});
}
