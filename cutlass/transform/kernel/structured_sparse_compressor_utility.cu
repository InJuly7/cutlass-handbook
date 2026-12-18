/* demo-meta
{
  "id": "cutlass.transform.kernel.structured_sparse_compressor_utility",
  "learned": false,
  "title": "StructuredSparseCompressorUtility · 计算结构化稀疏压缩所需的缓冲区大小",
  "standard": "c++17",
  "section": "cutlass/transform/kernel",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "StructuredSparseCompressorUtility": "从专家形状、A 的步长与主循环稀疏配置计算压缩 A 和元数据 E 的对齐尺寸。"
  },
  "knowledge_points": [
    "核对 FP16 的 128×128 输入、128×64 压缩结果和 2,048 字节元数据。"
  ],
  "prerequisites": [
    "cutlass.gemm.op_class_sparse_tensor_op",
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.kernel_schedule",
    "cutlass.gemm.stage_count_fixed",
    "cutlass.layout.tag_stride_a",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/transform/kernel/sparse_gemm_compressor.hpp>

using namespace cute;
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Problem = Shape<int, int, int, int>;
using Mainloop = cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassSparseTensorOp, Half, Row, 8, Half, Column, 8,
    float, Shape<_128, _128, _128>, Shape<_1, _1, _1>,
    cutlass::gemm::collective::StageCount<2>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
using Config = Mainloop::SparseConfig;
using Utility = cutlass::transform::kernel::StructuredSparseCompressorUtility<Problem, Half, Row, Config>;

int main() {
    using Stride = cutlass::gemm::TagToStrideA_t<Row>;
    const auto stride = Stride{128, _1{}, 128 * 128};
    const Utility dimensions(Problem{128, 128, 128, 1}, stride);
    assert(dimensions.get_tensorA_m_physical() == 128);
    assert(dimensions.get_tensorA_k_physical() == 64);
    assert(dimensions.get_raw_tensor_A_bytes() == 2 * 128 * 128);
    assert(dimensions.get_compressed_tensor_A_bytes() == 2 * 128 * 64);
    assert(dimensions.get_tensor_E_bytes() == 128 * 16);
}
