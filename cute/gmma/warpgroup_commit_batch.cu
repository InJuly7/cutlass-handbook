/* demo-meta
{
  "id": "cute.gmma.warpgroup_commit_batch",
  "learned": false,
  "title": "warpgroup_commit_batch · 提交当前异步乘加组",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "warpgroup_commit_batch": "把此前未提交的异步矩阵乘加操作归入一个组."
  },
  "knowledge_points": [
    "此处只提交一个空组, 有数据的情况见组合实验."
  ],
  "prerequisites": [
    "cute.gmma.warpgroup_arrive"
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
}

int main() {
    probe<<<1, 128>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
