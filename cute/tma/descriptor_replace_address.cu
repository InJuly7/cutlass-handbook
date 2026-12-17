/* demo-meta
{
  "id": "cute.tma.descriptor_replace_address",
  "learned": false,
  "title": "tma_descriptor_replace_addr_in_shared_mem · 替换共享描述符的全局基址",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "tma_descriptor_replace_addr_in_shared_mem": "替换共享描述符的全局基址"
  },
  "knowledge_points": [
    "将基址改为同一分配的后半部分. 发布和 acquire 后, 坐标 (0, 1) 读取新基址的第二行."
  ],
  "prerequisites": [
    "cute.tma.load_2d",
    "cute.tma.descriptor_publish"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;
using Barrier = cutlass::arch::ClusterTransactionBarrier;

__global__ void probe(TmaDescriptor* map, float const* data) {
    alignas(128) __shared__ float scratch[16];
    __shared__ uint64_t barrier;
    alignas(128) __shared__ TmaDescriptor shared_map;
    if (threadIdx.x == 0) {
        shared_map = *map;
        tma_descriptor_replace_addr_in_shared_mem(shared_map, data + 64);
    }
    __syncwarp();
    tma_descriptor_cp_fence_release(map, shared_map);
    __syncwarp();
    if (threadIdx.x == 0) {
        Barrier::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
        Barrier::arrive_and_expect_tx(&barrier, sizeof(scratch));
        constexpr auto hint = static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL);
        tma_descriptor_fence_acquire(map);
        SM90_TMA_LOAD_2D::copy(map, &barrier, hint, scratch, 0, 1);
    }
    __syncthreads();
    Barrier::wait(&barrier, 0);
    if (threadIdx.x < 16) assert(scratch[threadIdx.x] == 81 + threadIdx.x);
}

int main() {
    float* data;
    auto status = cudaMallocManaged(&data, 128 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 128; ++i) data[i] = i + 1;
    auto g = make_tensor(make_gmem_ptr(data), make_layout(make_shape(_16{}, _4{}), make_stride(_1{}, 16)));
    auto tile = make_shape(_16{}, _1{});
    auto atom = make_tma_atom(SM90_TMA_LOAD{}, g, make_layout(tile), tile);
    TmaDescriptor* map;
    status = cudaMallocManaged(&map, sizeof(TmaDescriptor));
    assert(status == cudaSuccess);
    *map = *atom.get_tma_descriptor();
    probe<<<1, 32>>>(map, data);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(map);
    assert(status == cudaSuccess);
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
