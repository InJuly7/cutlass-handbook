/* demo-meta
{
  "id": "cute.gmma.warpgroup_reg_alloc",
  "learned": false,
  "title": "warpgroup_reg_alloc · 增加每线程的寄存器预算",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "warpgroup_reg_alloc": "在 Hopper 上为整个 warpgroup 增加寄存器预算. 模板参数是调整后的每线程寄存器数."
  },
  "knowledge_points": [
    "只编译设备入口, 不发起调整. 实际执行要求整个组一致参与, 增加预算时还要保证有可用寄存器."
  ],
  "prerequisites": [
    "cutlass.pipeline.warpgroup_size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/arch/reg_reconfig.h>

using namespace cute;

__global__ void change_budget() {
    cutlass::arch::warpgroup_reg_alloc<32>();
}

int main() {
    static_assert(cutlass::NumThreadsPerWarpGroup == 128);
}
