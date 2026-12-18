/* demo-meta
{
  "id": "cutlass.pipeline.tma_empty_barriers",
  "learned": false,
  "title": "PipelineTmaAsync::SharedStorage::empty_barrier_ - 每个槽对应一个 empty 屏障, 记录消费释放",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineTmaAsync::SharedStorage::empty_barrier_": "每个槽对应一个 empty 屏障, 记录消费释放."
  },
  "knowledge_points": [
    "每个槽对应一个 empty 屏障, 记录消费释放. 两槽对应两个数组元素."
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
    static_assert(std::extent_v<decltype(PipelineTmaAsync::SharedStorage::empty_barrier_)> == 2);
    alignas(16) __shared__ unsigned char bytes[sizeof(Storage)];
    auto& storage = *reinterpret_cast<Storage*>(bytes);
    assert(&storage.empty_barrier_[1] != &storage.empty_barrier_[0]);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
