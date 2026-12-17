/* demo-meta
{
  "id": "cute.arch.sm100_mma_f16bf16_ss",
  "learned": false,
  "title": "SM100_MMA_F16BF16_SS · 提交共享内存操作数的 BF16 MMA",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM100_MMA_F16BF16_SS": "接受共享存储的 A 和 B 描述符，并将结果累加到 Tensor Memory。"
  },
  "knowledge_points": [
    "用 BF16 输入构造 M=64、N=64 的 TiledMMA，核对共享存储操作数的实现只需要一个 CTA。"
  ],
  "prerequisites": [
    "cutlass.numeric.bf16",
    "cute.arch.umma_major",
    "cute.atom.make_tiled_mma",
    "cute.layout.size"
  ],
  "cuda_arch": "sm_100a",
  "compile_only": true
}
*/
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm100_umma.hpp>

using Op = cute::SM100_MMA_F16BF16_SS<
    cutlass::bfloat16_t, cutlass::bfloat16_t, float,
    64, 64, cute::UMMA::Major::K, cute::UMMA::Major::K>;
int main() {
    auto mma = cute::make_tiled_mma(Op{});
    static_assert(cute::size(typename decltype(mma)::AtomThrID{}) == 1);
}
