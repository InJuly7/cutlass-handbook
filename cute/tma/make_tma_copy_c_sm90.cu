/* demo-meta
{
  "id": "cute.tma.make_tma_copy_c_sm90",
  "learned": false,
  "title": "make_tma_copy_C_sm90 · 为 C/D 矩阵建立二维 TMA 计划",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_tma_copy_C_sm90": "从 CTA 形状 MNK 中取 M、N 两轴构造 C/D TMA 计划."
  },
  "knowledge_points": [
    "保持 M、N 相同并改变 K, 核对两个写出计划的 tile 形状与参与者数量一致."
  ],
  "prerequisites": [
    "cute.tma.make_tma_copy_a_sm90",
    "cute.tma.make_tma_copy_b_sm90",
    "cute.arch.sm90_tma_store"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;
int main() {
    float* dst;
    auto status = cudaMalloc(&dst, 8 * 16 * sizeof(float));
    assert(status == cudaSuccess);
    auto dims = make_shape(_8{}, _16{});
    auto smem = make_layout(dims);
    auto gmem = make_tensor(make_gmem_ptr(dst), make_layout(dims, make_stride(_1{}, 8)));
    auto first = make_tma_copy_C_sm90(SM90_TMA_STORE{}, gmem, smem, make_shape(_8{},_16{},_32{}));
    auto second = make_tma_copy_C_sm90(SM90_TMA_STORE{}, gmem, smem, make_shape(_8{},_16{},_64{}));
    static_assert(tile_size<0>(first) == 8 && tile_size<1>(first) == 16);
    static_assert(tile_size<0>(second) == 8 && tile_size<1>(second) == 16);
    static_assert(size(first) == 1 && size(second) == 1);
    status = cudaFree(dst);
    assert(status == cudaSuccess);
}
