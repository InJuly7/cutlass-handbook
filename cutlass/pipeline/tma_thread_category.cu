/* demo-meta
{
  "id": "cutlass.pipeline.tma_thread_category",
  "learned": false,
  "title": "Pipeline::ThreadCategory · 标记流水线线程的参与角色",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "Pipeline::ThreadCategory": "role 字段区分生产者、消费者、双角色和不参与线程，参数默认角色为 NonParticipant。"
  },
  "knowledge_points": [
    "分别检查 PipelineTmaAsync 和 PipelineAsync 的线程角色及默认配置。"
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_tma_async",
    "cutlass.pipeline.pipeline_async"
  ]
}
*/
#include <cassert>
#include <cutlass/pipeline/sm90_pipeline.hpp>

template <class Pipeline>
__device__ void check_role() {
    using Role = typename Pipeline::ThreadCategory;
    typename Pipeline::Params params{};
    assert(params.role == Role::NonParticipant);
    params.role = Role::Producer;
    assert(params.role == Role::Producer);
    params.role = Role::Consumer;
    assert(params.role == Role::Consumer);
    params.role = Role::ProducerConsumer;
    assert(params.role != Role::Consumer);
}

__global__ void probe() {
    check_role<cutlass::PipelineTmaAsync<2>>();
    check_role<cutlass::PipelineAsync<2>>();
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
