/* demo-meta
{
  "id": "cute.arch.cluster_barrier_type",
  "learned": false,
  "title": "ClusterBarrier - 共享内存中的屏障对象",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ClusterBarrier": "Hopper mbarrier 的 CUTLASS 封装. 屏障存储须位于共享内存, 通过初始化方法设置."
  },
  "knowledge_points": [
    "完整对象不能直接默认构造, 底层占一个 uint64_t."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/arch/barrier.h>
#include <type_traits>

__global__ void probe() {
    using B = cutlass::arch::ClusterBarrier;
    static_assert(sizeof(B) == sizeof(uint64_t));
    static_assert(!std::is_default_constructible_v<B>);
    __shared__ uint64_t storage;
    assert(reinterpret_cast<uintptr_t>(&storage) % alignof(uint64_t) == 0);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
