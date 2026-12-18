/* demo-meta
{
  "id": "cute.gmma.smem_selector",
  "learned": false,
  "title": "ss_smem_selector - 选择能整除块形状的重排布局",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ss_smem_selector": "根据连续方向, 元素类型和块形状选择可铺满的共享布局. 此入口位于 CUTLASS 的 detail 命名空间."
  },
  "knowledge_points": [
    "对 half 类型将连续 K 从 64 缩到 32, 对应重排宽度从 128 降到 64 字节."
  ],
  "prerequisites": [
    "cute.gmma.major",
    "cute.arch.layout_k_sw128",
    "cute.arch.layout_k_sw64_atom"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;

__global__ void probe() {
    using H = cutlass::half_t;
    using cutlass::gemm::collective::detail::ss_smem_selector;
    auto large = ss_smem_selector<GMMA::Major::K, H, _64, _64>();
    auto small = ss_smem_selector<GMMA::Major::K, H, _64, _32>();
    static_assert(std::is_same_v<decltype(large), GMMA::Layout_K_SW128_Atom<H>>);
    static_assert(std::is_same_v<decltype(small), GMMA::Layout_K_SW64_Atom<H>>);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
