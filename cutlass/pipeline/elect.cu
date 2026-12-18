/* demo-meta
{
  "id": "cutlass.pipeline.elect",
  "learned": false,
  "title": "elect_one_sync · 从一个 warp 选出发起者",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "elect_one_sync": "在共同参与的线程中选出一个执行者, 不依赖其具体 lane 编号."
  },
  "knowledge_points": [
    "全部 32 个线程参与投票. 选中位的数量恰好为 1."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/arch/cluster_sm90.hpp>

using namespace cute;

__global__ void probe() {
    bool elected = elect_one_sync();
    unsigned votes = __ballot_sync(0xffffffffu, elected);
    assert(__popc(votes) == 1);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
