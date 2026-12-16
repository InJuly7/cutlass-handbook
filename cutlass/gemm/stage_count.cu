/* demo-meta
{
  "id": "cutlass.gemm.stage_count",
  "learned": false,
  "title": "StageCountAutoCarveout · 预留共享存储容量",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "StageCountAutoCarveout": "为其他共享存储预留容量后推导级数"
  },
  "knowledge_points": [
    "模板实参的单位为字节. 4096 表示先扣除 4 KiB."
  ],
  "prerequisites": []
}
*/
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using Policy = cutlass::gemm::collective::StageCountAutoCarveout<4096>;
    static_assert(Policy::bytes == 4096);
}
