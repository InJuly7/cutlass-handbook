/* demo-meta
{
  "id": "cutlass.epilogue.ptr_array_no_smem_warp_specialized_1sm",
  "learned": false,
  "title": "PtrArrayNoSmemWarpSpecialized1Sm · 单 SM 指针数组无共享内存尾处理",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PtrArrayNoSmemWarpSpecialized1Sm": "单 SM 指针数组无共享内存尾处理"
  },
  "knowledge_points": [
    "用两个编译断言验证它是基础调度的一个独立变体。"
  ],
  "prerequisites": [
    "cutlass.epilogue.no_smem_warp_specialized_1sm"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/dispatch_policy.hpp>

namespace epi = cutlass::epilogue;

int main() {
    using Schedule = epi::PtrArrayNoSmemWarpSpecialized1Sm;
    using BaseSchedule = epi::NoSmemWarpSpecialized1Sm;
    static_assert(std::is_base_of_v<BaseSchedule, Schedule>);
    static_assert(!std::is_same_v<BaseSchedule, Schedule>);
}
