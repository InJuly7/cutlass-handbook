/* demo-meta
{
  "id": "cute.tma.descriptor_replace_shape_stride",
  "learned": false,
  "title": "tma_descriptor_replace_dims_strides_in_shared_mem · 替换共享描述符的形状和字节步长",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "tma_descriptor_replace_dims_strides_in_shared_mem": "替换共享描述符的形状和字节步长"
  },
  "knowledge_points": [
    "将行数从 4 改为 2, 行步长从 64 字节改为 128 字节. 保持坐标 (0, 1) 不变, 校验它现从元素 32 开始."
  ],
  "prerequisites": [
    "cute.tma.load_2d",
    "cute.tma.descriptor_publish",
    "cutlass.numeric.array",
    "cute.layout.array"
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

__global__ void probe(TmaDescriptor* map) {
    alignas(128) __shared__ float scratch[16];
    __shared__ uint64_t barrier;
    alignas(128) __shared__ TmaDescriptor shared_map;
    if (threadIdx.x == 0) {
        shared_map = *map;
        cute::array<uint32_t, 5> shape{16, 2, 1, 1, 1};
        cute::array<uint64_t, 5> bytes{0, 128, 0, 0, 0};
        tma_descriptor_replace_dims_strides_in_shared_mem(shared_map, shape, bytes);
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
    if (threadIdx.x < 16) assert(scratch[threadIdx.x] == 33 + threadIdx.x);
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
    probe<<<1, 32>>>(map);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(map);
    assert(status == cudaSuccess);
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
