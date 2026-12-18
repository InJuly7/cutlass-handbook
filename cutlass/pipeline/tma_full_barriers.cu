/* demo-meta
{
  "id": "cutlass.pipeline.tma_full_barriers",
  "learned": false,
  "title": "PipelineTmaAsync::SharedStorage::full_barrier_ - 每个槽对应一个 full 屏障, 记录生产完成",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineTmaAsync::SharedStorage::full_barrier_": "每个槽对应一个 full 屏障, 记录生产完成."
  },
  "knowledge_points": [
    "每个槽对应一个 full 屏障, 记录生产完成. 两槽对应两个数组元素."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_tma_async"
  ]
}
*/
#include <cassert>
#include <cutlass/pipeline/pipeline.hpp>
#include <type_traits>

__global__ void probe() {
    using PipelineTmaAsync = cutlass::PipelineTmaAsync<2>;
    using Storage = PipelineTmaAsync::SharedStorage;
    static_assert(std::extent_v<decltype(PipelineTmaAsync::SharedStorage::full_barrier_)> == 2);
    alignas(16) __shared__ unsigned char bytes[sizeof(Storage)];
    auto& storage = *reinterpret_cast<Storage*>(bytes);
    assert(&storage.full_barrier_[1] != &storage.full_barrier_[0]);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
