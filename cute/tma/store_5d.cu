/* demo-meta
{
  "id": "cute.tma.store_5d",
  "learned": false,
  "title": "SM90_TMA_STORE_5D - 向五维全局张量写回",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_TMA_STORE_5D": "向五维全局张量写回"
  },
  "knowledge_points": [
    "通过带填充的轴步长保留五维坐标. 从 (0, 1, 1, 1, 1) 写入 16 个 float, 检查其余元素保持初值."
  ],
  "prerequisites": [
    "cute.tma.store_3d",
    "cute.tma.load_5d"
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
        SM90_TMA_STORE_5D::copy(&map, scratch, 0, 1, 1, 1, 1);
        tma_store_arrive();
        tma_store_wait<0>();
    }
}

int main() {
    float* data;
    auto status = cudaMallocManaged(&data, 2736 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 2736; ++i) data[i] = 5.f;
    auto g = make_tensor(make_gmem_ptr(data), make_layout(make_shape(_16{}, _2{}, _2{}, _2{}, _2{}), make_stride(_1{}, 32, 128, 512, 2048)));
    auto tile = make_shape(_16{}, _1{}, _1{}, _1{}, _1{});
    auto atom = make_tma_atom(SM90_TMA_STORE{}, g, make_layout(tile), tile);
    probe<<<1, 32>>>(*atom.get_tma_descriptor());
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 2736; ++i) {
        float expected = i >= 2720 ? i - 2719.f : 5.f;
        assert(data[i] == expected);
    }
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
