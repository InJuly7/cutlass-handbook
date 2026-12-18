/* demo-meta
{
  "id": "cute.gmma.warpgroup_arrive",
  "learned": false,
  "title": "warpgroup_arrive - 为异步矩阵乘建立寄存器顺序",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "warpgroup_arrive": "在 warpgroup 发起异步乘加前建立寄存器访问顺序."
  },
  "knowledge_points": [
    "4 个 warp 共同执行, 不单独等待乘加完成."
  ],
  "prerequisites": [],
  "warp_reason": "WGMMA 的协作单位是完整的 128 线程 warpgroup."
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

__global__ void probe() {
    warpgroup_arrive();
}

int main() {
    probe<<<1, 128>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
