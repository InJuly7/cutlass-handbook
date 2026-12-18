/* demo-meta
{
  "id": "cute.tma.tma_desc_commit_group",
  "learned": false,
  "title": "tma_desc_commit_group - 提交描述符相关的异步操作组",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "tma_desc_commit_group": "提交当前线程的 bulk async-group. 与 tma_store_arrive 使用相同的底层提交指令."
  },
  "knowledge_points": [
    "提交一个实际写出组并用 tma_store_wait<0>() 等待. kernel 结束后核对写出的 16 个元素与区域外的哨兵值."
  ],
  "prerequisites": [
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
        SM90_TMA_STORE_2D::copy(&map, scratch, 0, 2);
        tma_desc_commit_group();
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
        float expected = i >= 16 && i < 32 ? 0 + i - 16 + 1 : 5.f;
        assert(data[i] == expected);
    }
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
