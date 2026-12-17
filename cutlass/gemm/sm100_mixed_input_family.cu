/* demo-meta
{
  "id": "cutlass.gemm.sm100_mixed_input_family",
  "learned": false,
  "title": "KernelScheduleSm100MixedInputGemm · 识别 SM100 混合输入调度族",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelScheduleSm100MixedInputGemm": "识别 SM100 混合输入调度族"
  },
  "knowledge_points": [
    "使用编译断言验证具体调度在构建器中所属的调度族。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm100_mixed_input_1sm"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

using namespace cute;
namespace cg = cutlass::gemm;

int main() {
    static_assert(std::is_base_of_v<cg::KernelScheduleSm100MixedInputGemm,
        cg::KernelTmaWarpSpecialized1SmMixedInputSm100>);
}
