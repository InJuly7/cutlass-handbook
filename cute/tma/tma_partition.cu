/* demo-meta
{
  "id": "cute.tma.tma_partition",
  "learned": false,
  "title": "tma_partition · 配对全局坐标和共享内存",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "tma_partition": "把首轴按 TMA 原子的传输单位切分. 调用时先传共享张量, 返回时共享分片排在最后."
  },
  "knowledge_points": [
    "将前两轴合并后得到 256 个值. 单播简写与显式的单参与者布局给出同样的分片大小."
  ],
  "prerequisites": [
    "cute.tma.make_tma_atom",
    "cute.arch.get_tma_tensor",
    "cute.tensor.make_smem_ptr",
    "cute.tensor.group_modes",
    "cute.layout.layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

template<class Load>
__global__ void probe(CUTE_GRID_CONSTANT Load const load, float* src) {
    alignas(1024) __shared__ float storage[256];
    auto dims = make_shape(_32{}, _8{});
    auto layout_s = tile_to_shape(GMMA::Layout_MN_SW128_Atom<float>{}, dims);
    auto s = make_tensor(make_smem_ptr(storage), layout_s);
    auto g = load.get_tma_tensor(dims);
    auto [from, to] = tma_partition(load, group_modes<0, 2>(s), group_modes<0, 2>(g));

    assert(size<0>(from) == 256 && size<0>(to) == 256);
    auto [x, y] = tma_partition(load, _0{}, cute::Layout<_1>{},
                                group_modes<0, 2>(s), group_modes<0, 2>(g));
    assert(size(x) == size(from) && size(y) == size(to));
}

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
    probe<<<1, 32>>>(load, src);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(src);
    assert(status == cudaSuccess);
}
