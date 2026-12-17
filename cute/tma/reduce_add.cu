/* demo-meta
{
  "id": "cute.tma.reduce_add",
  "learned": false,
  "title": "SM90_TMA_REDUCE_ADD · 按坐标参数个数选择张量累加指令",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_TMA_REDUCE_ADD": "按坐标参数个数选择张量累加指令"
  },
  "knowledge_points": [
    "传入三个坐标选择 3D 路径. 全局目标初值为 5, 逐项确认目标 tile 累加且邻接元素仍为 5."
  ],
  "prerequisites": [
    "cute.tma.reduce_add_3d"
  ],
  "cuda_arch": "sm_90a"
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
        SM90_TMA_REDUCE_ADD::copy(&map, scratch, 0, 2, 1);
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
        float expected = i >= 48 && i < 64 ? 5 + i - 48 + 1 : 5.f;
        assert(data[i] == expected);
    }
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
