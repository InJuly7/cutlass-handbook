/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_state",
  "learned": false,
  "title": "PipelineState · 区分槽号与轮次",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "primitives": {
    "PipelineState": "记录流水线游标, 递增时更新槽号和相位"
  },
  "knowledge_points": [
    "PipelineState 的 index 循环复用, phase 每圈翻转",
    "读写游标独立递增, 改变游标本身不会等待 barrier"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/pipeline/pipeline.hpp>

__global__ void check_state() {
    cutlass::PipelineState<2> write, read;
    for (int step = 0; step < 6; ++step) {
        assert(write.index() == step % 2);
        assert(write.phase() == (step / 2) % 2);
        ++write;
        assert(read.index() != write.index());
        ++read;
        assert(read.phase() == write.phase());
    }
}

int main() {
    check_state<<<1, 1>>>();
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
