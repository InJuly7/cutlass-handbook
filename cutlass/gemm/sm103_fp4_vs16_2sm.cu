/* demo-meta
{
  "id": "cutlass.gemm.sm103_fp4_vs16_2sm",
  "learned": false,
  "title": "KernelTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103 · 选择 SM103 FP4 的向量长度 16 调度",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103": "选择 SM103 FP4 的向量长度 16 调度"
  },
  "knowledge_points": [
    "用静态断言确认 2 SM 调度标签的默认预取策略为使用 TMA 预取。"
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
    using Default = cg::KernelTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103;
    using Explicit = cg::KernelTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103TmaPrefetch;
    static_assert(std::is_same_v<Default, Explicit>);
}
