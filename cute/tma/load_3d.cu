/* demo-meta
{
  "id": "cute.tma.load_3d",
  "learned": false,
  "title": "SM90_TMA_LOAD_3D - 从 3 维描述符读取一块",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_TMA_LOAD_3D": "用原始描述符, 完成屏障, 共享内存地址和各轴坐标发起拷贝."
  },
  "knowledge_points": [
    "从坐标 (0, 2, 1) 读取连续 16 个 float. 完成屏障翻转 phase 后, 逐项核对源位置和值."
  ],
  "prerequisites": [
    "cute.tma.tma_descriptor",
    "cute.tma.cache_hint_sm90",
    "cute.arch.transaction_barrier",
    "cute.tma.load_2d",
    "cute.arch.arrive_and_expect_tx"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;
using Barrier = cutlass::arch::ClusterTransactionBarrier;

__global__ void probe(CUTE_GRID_CONSTANT TmaDescriptor const map) {
    alignas(128) __shared__ float scratch[16];
    __shared__ uint64_t barrier;
    if (threadIdx.x == 0) {
        Barrier::init(&barrier, 1);
        cutlass::arch::fence_barrier_init();
        Barrier::arrive_and_expect_tx(&barrier, sizeof(scratch));
        constexpr auto hint = static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL);
        SM90_TMA_LOAD_3D::copy(&map, &barrier, hint, scratch, 0, 2, 1);
    }
    __syncthreads();
    Barrier::wait(&barrier, 0);
    if (threadIdx.x < 16) assert(scratch[threadIdx.x] == 49 + threadIdx.x);
}

int main() {
    float* data;
    auto status = cudaMallocManaged(&data, 64 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 64; ++i) data[i] = i + 1;
    auto g = make_tensor(make_gmem_ptr(data), make_layout(make_shape(_8{}, _4{}, _2{}), make_stride(_1{}, 8, 32)));
    auto tile = make_shape(_8{}, _2{}, _1{});
    auto atom = make_tma_atom(SM90_TMA_LOAD{}, g, make_layout(tile), tile);
    probe<<<1, 32>>>(*atom.get_tma_descriptor());
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
