/* demo-meta
{
  "id": "cute.tma.store_3d",
  "learned": false,
  "title": "SM90_TMA_STORE_3D - 向 3 维全局张量写回",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_TMA_STORE_3D": "把共享内存的 tile 覆盖写到描述符指定的全局 tile."
  },
  "knowledge_points": [
    "仅写入从坐标 (0, 2, 1) 开始的 16 个元素. 区域外保持初值 5, 区域内等于输入."
  ],
  "prerequisites": [
    "cute.tma.tma_descriptor",
    "cute.tma.tma_store_fence",
    "cute.arch.tma_store_arrive",
    "cute.arch.tma_store_wait",
    "cute.tma.store_2d"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

__global__ void probe(CUTE_GRID_CONSTANT TmaDescriptor const map) {
    alignas(128) __shared__ float scratch[16];
    if (threadIdx.x == 0) {
        for (int i = 0; i < 16; ++i) scratch[i] = i + 1;
        tma_store_fence();
        SM90_TMA_STORE_3D::copy(&map, scratch, 0, 2, 1);
        tma_store_arrive();
        tma_store_wait<0>();
    }
}

int main() {
    float* data;
    auto status = cudaMallocManaged(&data, 64 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 64; ++i) data[i] = 5.f;
    auto g = make_tensor(make_gmem_ptr(data), make_layout(make_shape(_8{}, _4{}, _2{}), make_stride(_1{}, 8, 32)));
    auto tile = make_shape(_8{}, _2{}, _1{});
    auto atom = make_tma_atom(SM90_TMA_STORE{}, g, make_layout(tile), tile);
    probe<<<1, 32>>>(*atom.get_tma_descriptor());
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 64; ++i) {
        float expected = i >= 48 && i < 64 ? 0 + i - 48 + 1 : 5.f;
        assert(data[i] == expected);
    }
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
