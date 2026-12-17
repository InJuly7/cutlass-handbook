/* demo-meta
{
  "id": "cutlass.gemm.hopper_use_rmem_a",
  "learned": false,
  "title": "is_use_rmem_A · 判断 GMMA 的 A 是否走寄存器",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "is_use_rmem_A": "判断 GMMA 的 A 是否走寄存器"
  },
  "knowledge_points": [
    "依据两组输入断言实际返回值。属于 CUTLASS 构建器的 detail 辅助接口。"
  ],
  "prerequisites": [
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
    using A = cutlass::layout::RowMajor;
    using B = cutlass::layout::ColumnMajor;
    using Half = cutlass::half_t;
    static_assert(!detail::is_use_rmem_A<Half,A,Half,B>());
    static_assert(detail::is_use_rmem_A<cutlass::float_e4m3_t,A,Half,B>());
}
