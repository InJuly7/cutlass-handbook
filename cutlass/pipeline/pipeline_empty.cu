/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_empty",
  "learned": false,
  "title": "PipelineEmpty · 在共用代码中使用零槽流水线",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineEmpty": "在共用代码中使用零槽流水线"
  },
  "knowledge_points": [
    "实例化零槽流水线, 一个 warp 调用成对的生产与消费接口, 并验证状态始终停在初值."
  ],
  "prerequisites": [
    "cutlass.pipeline.producer_commit",
    "cutlass.pipeline.consumer_release"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

__global__ void verify() {
    cutlass::PipelineEmpty::SharedStorage storage{};
    cutlass::PipelineEmpty pipe(storage, {});
    auto state = cutlass::PipelineEmpty::PipelineState{};
    static_assert(cutlass::PipelineEmpty::Stages == 0);
    pipe.producer_acquire(state);
    pipe.producer_commit(state);
    pipe.consumer_wait(state);
    pipe.consumer_release(state);
    ++state;
    assert(state.index() == 0 && state.count() == 0 && state.phase() == 0);
}

int main() {

    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
