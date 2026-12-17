/* demo-meta
{
  "id": "cute.tma.make_tma_atom_b_sm100",
  "learned": false,
  "title": "make_tma_atom_B_sm100 · 按 Blackwell MMA 的 B 分片构造 TMA atom",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_tma_atom_B_sm100": "按 Blackwell MMA 的 B 分片构造 TMA atom"
  },
  "knowledge_points": [
    "一个不对称的 (128, 256, 64) tile 将 B 的全局坐标映射为 (256, 64). 在主机检查双 CTA 加载描述符和坐标视图."
  ],
  "prerequisites": [
    "cute.arch.sm100_mma_f16bf16_2x1sm_ss",
    "cute.arch.umma_major",
    "cute.arch.layout_k_sw128",
    "cute.arch.tile_to_mma_shape",
    "cute.atom.partition_shape_b",
    "cute.atom.make_tiled_mma",
    "cute.tensor.make_gmem_ptr",
    "cute.tma.sm100_tma_2sm_load",
    "cute.tma.get_tma_descriptor",
    "cute.arch.get_tma_tensor",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/atom/copy_traits_sm100_tma.hpp>

using namespace cute;

int main() {
    using H = cutlass::half_t;
    constexpr auto k = UMMA::Major::K;
    using Op = SM100_MMA_F16BF16_2x1SM_SS<H, H, float, 128, 256, k, k>;
    auto mma = make_tiled_mma(Op{});
    auto tile = make_shape(_128{}, _256{}, _64{});
    auto global_shape = make_shape(Int<256>{}, _64{});
    H* data = nullptr;
    auto status = cudaMalloc(&data, 256 * 64 * sizeof(H));
    assert(status == cudaSuccess);
    auto global = make_tensor(make_gmem_ptr(data), make_layout(global_shape, make_stride(_64{}, _1{})));
    auto sliced = partition_shape_B(mma, global_shape);
    auto smem = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<H>{}, sliced);
    auto cluster = make_shape(_2{}, _1{}, _1{}, _1{});
    auto atom = make_tma_atom_B_sm100(SM100_TMA_2SM_LOAD{}, global, smem, tile, mma, cluster);
    auto coords = atom.get_tma_tensor(global_shape);
    assert(size<0>(coords) == 256 && size<1>(coords) == 64);
    assert(atom.get_tma_descriptor() != nullptr);
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
