/* demo-meta
{
  "id": "cute.tma.make_tma_atom",
  "learned": false,
  "title": "make_tma_atom - 以单个块构造传输原子",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_tma_atom": "根据全局张量, 共享布局与块形状生成 Copy_Atom. 原子描述一次指令, 可进一步用于分片."
  },
  "knowledge_points": [
    "32x8 个 float 恰好由本例的一个原子覆盖, 源和目标的值数都是 256."
  ],
  "prerequisites": [
    "cute.arch.make_tma_copy",
    "cute.atom.copy_atom",
    "cute.atom.copy_atom_num_val_src",
    "cute.atom.copy_atom_num_val_dst"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

int main() {
    auto dims = make_shape(_32{}, _8{});
    int ld = 32;
    auto grid = make_layout(dims, make_stride(_1{}, ld));
    auto shared = tile_to_shape(GMMA::Layout_MN_SW128_Atom<float>{}, dims);
    float* src;
    auto status = cudaMallocManaged(&src, 256 * sizeof(float));
    assert(status == cudaSuccess);
    auto x = make_tensor(make_gmem_ptr(src), grid);
    auto load = make_tma_atom(SM90_TMA_LOAD{}, x, shared, dims);
    static_assert(decltype(load)::NumValSrc == 256);
    static_assert(decltype(load)::NumValDst == 256);
    status = cudaFree(src);
    assert(status == cudaSuccess);
}
