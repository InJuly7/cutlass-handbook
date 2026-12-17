/* demo-meta
{
  "id": "cutlass.gemm.hopper_input_fp8",
  "learned": false,
  "title": "is_input_fp8 · 识别两个 Hopper FP8 输入类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "is_input_fp8": "识别两个 Hopper FP8 输入类型"
  },
  "knowledge_points": [
    "依据两组输入断言实际返回值。属于 CUTLASS 构建器的 detail 辅助接口。"
  ],
  "prerequisites": [
    "cute.arch.float_e4m3",
    "cutlass.numeric.fp8_e5m2",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/builders/sm90_common.inl>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
namespace cg = cutlass::gemm;

int main() {
    namespace detail = cg::collective::detail;
    static_assert(detail::is_input_fp8<cutlass::float_e4m3_t, cutlass::float_e5m2_t>());
    static_assert(!detail::is_input_fp8<cutlass::float_e4m3_t, cutlass::half_t>());
}
