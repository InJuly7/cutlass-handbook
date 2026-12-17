/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_state",
  "learned": false,
  "title": "PipelineState · 区分槽号与轮次",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineState": "记录流水线游标, 递增时更新槽号和相位"
  },
  "knowledge_points": [
    "每次递增切换槽位, 每绕一圈翻转相位. 读写游标独立, 递增操作本身不等待数据.",
    "显式构造 (槽号, 相位, 计数) 后, advance 可以一次跨过多个槽. 从槽 1 前进 5 步恰好跨两圈."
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
    {
        cutlass::PipelineState<3> state(1, 0, 1);
        state.advance(5);
        assert(state.index() == 0 && state.phase() == 0 && state.count() == 6);
    }
}

int main() {
    check_state<<<1, 32>>>();
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
