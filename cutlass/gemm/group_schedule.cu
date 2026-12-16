/* demo-meta
{
  "id": "cutlass.gemm.group_schedule",
  "learned": false,
  "title": "GroupScheduleMode · 分组调度发生在哪里",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GroupScheduleMode": "选择在设备端调度, 或先在主机预计算每个块处理的问题."
  },
  "knowledge_points": [
    "kDeviceOnly 和 kHostPrecompute 是不同的选择."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/gemm/kernel/grouped_problem_visitor.h>

int main() {
    using Mode = cutlass::gemm::kernel::GroupScheduleMode;
    static_assert(Mode::kDeviceOnly != Mode::kHostPrecompute);
}
