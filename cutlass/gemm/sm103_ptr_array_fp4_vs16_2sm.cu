/* demo-meta
{
  "id": "cutlass.gemm.sm103_ptr_array_fp4_vs16_2sm",
  "learned": false,
  "title": "KernelPtrArrayTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103 · 选择 SM103 FP4 的向量长度 16 调度",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelPtrArrayTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103": "选择 SM103 FP4 的向量长度 16 调度"
  },
  "knowledge_points": [
    "用静态断言确认 2 SM 调度标签的默认预取策略为关闭。"
  ],
  "prerequisites": [],
  "cuda_arch": "sm_103a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

using namespace cute;
namespace cg = cutlass::gemm;

int main() {
    using Default = cg::KernelPtrArrayTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103;
    using Explicit = cg::KernelPtrArrayTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103DisablePrefetch;
    static_assert(std::is_same_v<Default, Explicit>);
}
