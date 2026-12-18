/* demo-meta
{
  "id": "cute.tma.tma_store_fence",
  "learned": false,
  "title": "tma_store_fence - 向 TMA 发布共享内存写入",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "tma_store_fence": "从普通共享内存访问切换到异步访问前发布先前的写入."
  },
  "knowledge_points": [
    "单线程填完一块共享内存后发布并发起写回. 同步后逐项核对写回的值."
  ],
  "prerequisites": [
    "cute.tma.get_tma_descriptor",
    "cute.arch.tma_store_wait",
    "cute.arch.tma_store_arrive",
    "cute.arch.tma_roundtrip"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

template<class Store>
__global__ void probe(CUTE_GRID_CONSTANT Store const store) {
    alignas(128) __shared__ float scratch[32];
    if (threadIdx.x == 0) {
        for (int i = 0; i < 32; ++i) scratch[i] = i + 1;
        tma_store_fence();
        auto s = make_tensor(make_smem_ptr(scratch), make_layout(make_shape(_32{})));
        auto g = store.get_tma_tensor(make_shape(_32{}));
        auto lane = store.get_slice(0);
        copy(store, lane.partition_S(s), lane.partition_D(g));
        tma_store_arrive();
        tma_store_wait<0>();
    }
}

int main() {
    float* data;
    auto status = cudaMallocManaged(&data, 32 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) data[i] = -1.f;
    auto g = make_tensor(make_gmem_ptr(data), make_layout(make_shape(_32{})));
    auto store = make_tma_copy(SM90_TMA_STORE{}, g, make_layout(make_shape(_32{})), make_shape(_32{}), _1{});
    probe<<<1, 32>>>(store);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) assert(data[i] == i + 1);
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
