/* demo-meta
{
  "id": "cutlass.epilogue.sm100_tma_dispatch",
  "learned": false,
  "title": "Sm100TmaWarpSpecialized · SM100 尾处理的流水线静态参数",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm100TmaWarpSpecialized": "SM100 尾处理的流水线静态参数"
  },
  "knowledge_points": [
    "分别检查读 C 与写 D 的缓冲级数、每个片段的元素个数和共享内存复用选项。"
  ],
  "prerequisites": [],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/dispatch_policy.hpp>

using namespace cute;

int main() {
    using Policy = cutlass::epilogue::Sm100TmaWarpSpecialized<2,3,8,false,true>;
    static_assert(Policy::StagesC == 2 && Policy::StagesD == 3);
    static_assert(Policy::FragmentSize == 8);
    static_assert(!Policy::ReuseSmemC && Policy::DelayTmaStore);
}
