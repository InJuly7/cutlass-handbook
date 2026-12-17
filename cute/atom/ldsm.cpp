/* demo-meta
{
  "id": "cute.atom.ldsm",
  "learned": false,
  "title": "SM75_U32x4_LDSM_N · 共享内存加载的目标宽度",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "SM75_U32x4_LDSM_N": "按非转置方式从共享内存加载矩阵片段的操作类型"
  },
  "knowledge_points": [
    "每个线程接收 4 个 32 位字, 等于 8 个半精度元素."
  ],
  "prerequisites": [
    "cute.atom.d_registers"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Load = SM75_U32x4_LDSM_N;
    static_assert(sizeof(Load::DRegisters) == 8 * sizeof(cutlass::half_t));
}
