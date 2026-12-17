/* demo-meta
{
  "id": "cutlass.epilogue.tma_warp_specialized_2sm",
  "learned": false,
  "title": "TmaWarpSpecialized2Sm · SM100 双 SM 的 TMA 尾处理",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TmaWarpSpecialized2Sm": "SM100 双 SM 的 TMA 尾处理"
  },
  "knowledge_points": [
    "该尾处理标签可默认构造，类型本身不存放运行时状态。由构建器使用该类型选中对应的 SM 数量和存储方式。"
  ],
  "prerequisites": [],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cutlass/epilogue/dispatch_policy.hpp>

int main() {
    using Schedule = cutlass::epilogue::TmaWarpSpecialized2Sm;
    static_assert(std::is_empty_v<Schedule>);
    static_assert(std::is_default_constructible_v<Schedule>);
}
