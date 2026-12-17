/* demo-meta
{
  "id": "cutlass.gemm.schedule_two_sm_family",
  "learned": false,
  "title": "KernelSchedule2Sm · 识别由两个 SM 协作的调度",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelSchedule2Sm": "识别由两个 SM 协作的调度"
  },
  "knowledge_points": [
    "使用编译断言验证具体调度在构建器中所属的调度族。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm100_dense_2sm"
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
    static_assert(std::is_base_of_v<cg::KernelSchedule2Sm,
        cg::KernelTmaWarpSpecialized2SmSm100>);
}
