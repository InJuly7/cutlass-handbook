/* demo-meta
{
  "id": "cutlass.gemm.stage_auto",
  "learned": false,
  "title": "StageCountAuto · 选择编译期调度策略",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "StageCountAuto": "根据主循环的配置自动推导缓冲级数."
  },
  "knowledge_points": [
    "策略作为类型参数传入构建器. 本例只检查该类型可实例化."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;

int main() {
    using Policy = cutlass::gemm::collective::StageCountAuto;
    static_assert(std::is_empty_v<Policy>);
}
