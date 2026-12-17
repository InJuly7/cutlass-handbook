/* demo-meta
{
  "id": "cutlass.epilogue.sm120_ptr_array_tma_dispatch",
  "learned": false,
  "title": "Sm120PtrArrayTmaWarpSpecialized · SM120 指针数组尾处理流水线",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm120PtrArrayTmaWarpSpecialized": "SM120 指针数组尾处理流水线"
  },
  "knowledge_points": [
    "分别检查读 C 与写 D 的缓冲级数、每个片段的元素个数和共享内存复用选项。指针数组策略还记录参与尾处理的 warp group 数。"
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
    using Policy = cutlass::epilogue::Sm120PtrArrayTmaWarpSpecialized<2,3,8,false,true,2>;
    static_assert(Policy::StagesC == 2 && Policy::StagesD == 3);
    static_assert(Policy::FragmentSize == 8);
    static_assert(!Policy::ReuseSmemC && Policy::DelayTmaStore);
    static_assert(Policy::NumEpilogueWarpGroups == 2);
}
