/* demo-meta
{
  "id": "cute.tma.reduce_add_2d",
  "learned": false,
  "title": "SM90_TMA_REDUCE_ADD_2D - 向 2 维全局张量累加",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_TMA_REDUCE_ADD_2D": "把共享内存的 tile 逐元素加到描述符指定的全局 tile."
  },
  "knowledge_points": [
    "仅写入从坐标 (0, 2) 开始的 16 个元素. 区域外保持初值 5, 区域内等于初值加输入."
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
        SM90_TMA_REDUCE_ADD_2D::copy(&map, scratch, 0, 2);
        tma_store_arrive();
        tma_store_wait<0>();
    }
}

int main() {
    float* data;
    auto status = cudaMallocManaged(&data, 32 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) data[i] = 5.f;
    auto g = make_tensor(make_gmem_ptr(data), make_layout(make_shape(_8{}, _4{}), make_stride(_1{}, 8)));
    auto tile = make_shape(_8{}, _2{});
    auto atom = make_tma_atom(SM90_TMA_STORE{}, g, make_layout(tile), tile);
    probe<<<1, 32>>>(*atom.get_tma_descriptor());
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) {
        float expected = i >= 16 && i < 32 ? 5 + i - 16 + 1 : 5.f;
        assert(data[i] == expected);
    }
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
