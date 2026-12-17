/* demo-meta
{
  "id": "cutlass.gemm.v2.gemm_universal_permute_a_layout",
  "learned": false,
  "title": "GemmUniversal::PermuteALayout · 查看输入 A 的置换类型",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversal::PermuteALayout": "经典设备层 GemmUniversal 通过别名公开输入 A 的地址置换类型。"
  },
  "knowledge_points": [
    "核对默认 NoPermute，再把输入 A 的模板参数改成四维行主序置换并核对别名。"
  ],
  "prerequisites": [
    "cutlass.layout.no_permute",
    "cutlass.layout.tensor_4d_permute_0213_row_major",
    "cutlass.gemm.device_gemm_universal_kernel",
    "cutlass.gemm.v2.default_gemm_universal_kernel"
  ]
}
*/
#include <type_traits>
#include <cutlass/gemm/device/gemm_universal.h>

int main() {
    using Half = cutlass::half_t;
    using Row = cutlass::layout::RowMajor;
    using Permuted = cutlass::layout::Tensor4DPermute0213RowMajor<2, 3>;
    using Baseline = cutlass::gemm::device::GemmUniversal<Half, Row, Half, Row, Half, Row>;
    static_assert(std::is_same_v<typename Baseline::PermuteALayout, cutlass::layout::NoPermute>);

    using GemmUniversal = cutlass::gemm::device::GemmUniversal<
        Half, Row, Half, Row, Half, Row, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
        cutlass::gemm::GemmShape<16, 8, 16>,
        cutlass::epilogue::thread::LinearCombination<Half, 8, float, float>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
        4, 8, 8, cutlass::arch::OpMultiplyAdd,
        cutlass::ComplexTransform::kNone, cutlass::ComplexTransform::kNone,
        false, false, false, cutlass::layout::NoPermute, Permuted, cutlass::layout::NoPermute>;
    static_assert(std::is_same_v<typename GemmUniversal::PermuteALayout, Permuted>);
}
