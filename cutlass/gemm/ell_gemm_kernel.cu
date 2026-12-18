/* demo-meta
{
  "id": "cutlass.gemm.ell_gemm_kernel",
  "learned": false,
  "title": "EllGemm::GemmKernel · 读取 Blocked-ELL 内核类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "EllGemm::GemmKernel": "公开设备包装器选定的 Blocked-ELL 内核."
  },
  "knowledge_points": [
    "分别读取行主序和列主序输出配置的内核类型, 核对两个内核类型不同且保留同一尾处理算子."
  ],
  "prerequisites": [
    "cutlass.gemm.ell_gemm",
    "cutlass.gemm.linear_combination_element_output"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/device/ell_gemm.h>

using namespace cutlass;
using namespace cutlass::gemm;
using H = half_t;
using Row = layout::RowMajor;
using Col = layout::ColumnMajor;
using Output = epilogue::thread::LinearCombination<H, 8, float, float>;
template<class Layout>
using BlockEll = device::EllGemm<H, Row, H, Col, H, Layout, float, arch::OpClassTensorOp, arch::Sm80,
    GemmShape<128, 128, 32>, GemmShape<64, 64, 32>, GemmShape<16, 8, 16>,
    Output>;

int main() {
    using EllGemm = BlockEll<Row>;
    using RowKernel = EllGemm::GemmKernel;
    using ColKernel = BlockEll<Col>::GemmKernel;
    static_assert(!std::is_same_v<RowKernel, ColKernel>);
    static_assert(std::is_same_v<typename RowKernel::Epilogue::OutputOp, Output>);
    static_assert(std::is_same_v<typename ColKernel::Epilogue::OutputOp, Output>);
}
