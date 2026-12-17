/* demo-meta
{
  "id": "cutlass.gemm.no_smem_warp_specialized",
  "learned": false,
  "title": "NoSmemWarpSpecialized · 选择尾处理调度标签",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "NoSmemWarpSpecialized": "供尾处理构建器选择不经共享内存缓存的尾处理."
  },
  "knowledge_points": [
    "标签不保存运行时状态."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/dispatch_policy.hpp>

using namespace cute;

int main() {
    using Schedule = cutlass::epilogue::NoSmemWarpSpecialized;
    static_assert(std::is_empty_v<Schedule>);
}
