/* demo-meta
{
  "id": "cutlass.pipeline.elect_one_leader_sync",
  "learned": false,
  "title": "elect_one_leader_sync - 取得 warp 中被选中的线程及其 lane 编号",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "elect_one_leader_sync": "取得 warp 中被选中的线程及其 lane 编号"
  },
  "knowledge_points": [
    "整个 warp 同步选出一个线程, 选中的 lane 编号与投票掩码一致, 每个参与线程都能读取这个编号."
  ],
  "prerequisites": [
    "cutlass.pipeline.elect"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/arch/cluster_sm90.hpp>

__global__ void probe() {
    auto [is_leader, leader_lane_id] = cute::elect_one_leader_sync();
    unsigned votes = __ballot_sync(0xffffffffu, is_leader);
    assert(__popc(votes) == 1);
    assert(leader_lane_id == unsigned(__ffs(votes) - 1));
    assert(bool(is_leader) == (threadIdx.x == leader_lane_id));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
