/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_state",
  "learned": false,
  "title": "PipelineState - 构造流水线游标",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineState": "保存固定槽数的流水线游标, 支持默认和显式构造及递增."
  },
  "knowledge_points": [
    "默认构造零起点游标, 也可指定槽号, 相位和累计计数. 递增游标更新状态, 不执行数据传输."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/pipeline/pipeline.hpp>
#include <type_traits>

__global__ void probe() {
    cutlass::PipelineState<2> reader;
    cutlass::PipelineState<2> writer(0, 1, 0);
    ++reader;
    ++writer;
    static_assert(std::is_same_v<decltype(reader), decltype(writer)>);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
