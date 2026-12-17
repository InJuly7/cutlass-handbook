/* demo-meta
{
  "id": "cute.gmma.warpgroup_wait",
  "learned": false,
  "title": "warpgroup_wait · 等到只剩指定数量的未完成组",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "warpgroup_wait": "模板参数给出允许仍在执行的最近组数. 读取全部结果前可以用 0 排空."
  },
  "knowledge_points": [
    "这里用空组演示调用顺序, 后面再检查实际结果."
  ],
  "prerequisites": [
    "cute.gmma.warpgroup_commit_batch"
  ],
  "warp_reason": "WGMMA 的协作单位是完整的 128 线程 warpgroup."
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

__global__ void probe() {
    warpgroup_arrive();
    warpgroup_commit_batch();
    warpgroup_wait<0>();
}

int main() {
    probe<<<1, 128>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
