/* demo-meta
{
  "id": "cute.gmma.ss_192",
  "learned": false,
  "title": "SM90_64x192x16_F32F16F16_SS · 核算共享内存输入的累加器数量",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "SM90_64x192x16_F32F16F16_SS": "两个输入来自共享内存, 半精度输入, 单精度累加."
  },
  "knowledge_points": [
    "一个 warpgroup 覆盖 64×192 个输出. 每个线程有 96 个 float 累加位置."
  ],
  "prerequisites": [
    "cute.gmma.major",
    "cute.atom.c_registers",
    "cutlass.pipeline.warpgroup_size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

int main() {
    using Op = SM90_64x192x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>;
    constexpr int outputs = 64 * 192;
    static_assert(std::extent_v<Op::CRegisters> == outputs / cutlass::NumThreadsPerWarpGroup);
    static_assert(sizeof(Op::CRegisters) == 96 * sizeof(float));
}
