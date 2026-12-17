/* demo-meta
{
  "id": "cutlass.gemm.hopper_ss_major_a",
  "learned": false,
  "title": "gmma_ss_tag_to_major_A · 将 A 布局转换为 GMMA 主维",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "gmma_ss_tag_to_major_A": "将 A 布局转换为 GMMA 主维"
  },
  "knowledge_points": [
    "依据两组输入断言实际返回值。属于 CUTLASS 构建器的 detail 辅助接口。"
  ],
  "prerequisites": [
    "cute.gmma.major",
    "cute.arch.float_e4m3",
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
    using Col = cutlass::layout::ColumnMajor;
    using Half = cutlass::half_t;
    static_assert(detail::gmma_ss_tag_to_major_A<Half, Col>() == GMMA::Major::MN);
    static_assert(detail::gmma_ss_tag_to_major_A<cutlass::float_e4m3_t, Col>() == GMMA::Major::K);
}
