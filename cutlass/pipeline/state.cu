/* demo-meta
{
  "id": "cutlass.pipeline.state",
  "learned": false,
  "title": "环形缓冲的槽位和相位",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "tags": [
    "cfx-article-src",
    "state"
  ],
  "knowledge_points": [
    "PipelineState 的 index 循环复用, phase 每圈翻转",
    "读写游标独立递增, 改变游标本身不会等待 barrier"
  ],
  "prerequisites": [
    "cutlass.pipeline.bytes"
  ],
  "references": [
    "https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/sm90_gemm_multistage.cu#L241-L271"
  ]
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
