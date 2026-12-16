/* demo-meta
{
  "id": "cutlass.gemm.kernel_schedule",
  "learned": false,
  "title": "KernelScheduleAuto · 自动选择主循环的调度方式",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelScheduleAuto": "把主循环的调度方式交给构建器在编译期选择."
  },
  "knowledge_points": [
    "该标签没有运行时字段. 具体选择还取决于架构和输入类型."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using Policy = cutlass::gemm::collective::KernelScheduleAuto;
    static_assert(std::is_empty_v<Policy>);
}
