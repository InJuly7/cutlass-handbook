/* demo-meta
{
  "id": "cutlass.pipeline.init_umma_masks",
  "learned": false,
  "title": "init_masks · 延迟构造 UMMA 双 CTA 完成掩码",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "init_masks": "延迟构造 UMMA 双 CTA 完成掩码"
  },
  "knowledge_points": [
    "关闭构造时的掩码计算, 通过 2×2 集群的 CTA 坐标补齐掩码. 编译双 CTA 的生产者提交通知."
  ],
  "prerequisites": [
    "cutlass.pipeline.pipeline_umma_async",
    "cutlass.pipeline.producer_commit"
  ],
  "cuda_arch": "sm_100a",
  "compile_only": true
}
*/
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

__global__ void verify(dim3 cta) {
    using Atom = cute::Shape<cute::_2, cute::_1, cute::_1>;
    using Cluster = cute::Shape<cute::_2, cute::_2, cute::_1>;
    using Pipe = cutlass::PipelineUmmaAsync<2, Atom>;
    alignas(16) __shared__ unsigned char bytes[sizeof(Pipe::SharedStorage)];
    auto& storage = *reinterpret_cast<Pipe::SharedStorage*>(bytes);
    Pipe::Params config{};
    config.role = Pipe::ThreadCategory::Producer;
    Pipe pipe(storage, config, Cluster{}, cute::true_type{}, cute::false_type{});
    pipe.init_masks(Cluster{}, cta);
    if (threadIdx.x == 0)
        pipe.producer_commit(cutlass::make_producer_start_state<Pipe>());
}
