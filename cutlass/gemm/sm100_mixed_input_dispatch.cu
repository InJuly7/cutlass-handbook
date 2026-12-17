/* demo-meta
{
  "id": "cutlass.gemm.sm100_mixed_input_dispatch",
  "learned": false,
  "title": "MainloopSm100TmaUmmaWarpSpecializedMixedInput · 分别配置输入加载和转换的流水线",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MainloopSm100TmaUmmaWarpSpecializedMixedInput": "分别配置输入加载和转换的流水线"
  },
  "knowledge_points": [
    "设置加载到转换为 3 级、转换到 MMA 为 2 级。历史接口 Stages 与加载到转换的级数一致。"
  ],
  "prerequisites": [],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

using namespace cute;

int main() {
    using Policy = cutlass::gemm::MainloopSm100TmaUmmaWarpSpecializedMixedInput<3,2,4,2>;
    static_assert(Policy::Load2TransformPipelineStageCount == 3);
    static_assert(Policy::Transform2MmaPipelineStageCount == 2);
    static_assert(Policy::Stages == Policy::Load2TransformPipelineStageCount);
}
