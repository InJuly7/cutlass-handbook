/* demo-meta
{
  "id": "cutlass.gemm.sm120_sparse_mxf8f6f4_acc2x4",
  "learned": false,
  "title": "KernelSparseTmaWarpSpecializedMxf8f6f4Acc2x4Sm120 · 构造 SM120 稀疏主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelSparseTmaWarpSpecializedMxf8f6f4Acc2x4Sm120": "为 MXFP8 输入及 2×4 累加器布局 选择专用 TMA 稀疏主循环。"
  },
  "knowledge_points": [
    "实例化单 CTA 主循环，核对稀疏元数据元素的位宽。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cute.arch.float_e4m3",
    "cutlass.gemm.mx_float8_t",
    "cutlass.gemm.sm120",
    "cutlass.gemm.op_class_block_scaled_sparse_tensor_op"
  ],
  "cuda_arch": "sm_120a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using A = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
    using B = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<128>, cute::Int<128>, cute::Int<256>>;
    using Cluster = cute::Shape<cute::Int<1>, cute::_1, cute::_1>;
    using Schedule = cutlass::gemm::KernelSparseTmaWarpSpecializedMxf8f6f4Acc2x4Sm120;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledSparseTensorOp,
        A, Row, 32, B, Col, 16, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Schedule>::CollectiveOp;
    static_assert(sizeof(typename Mainloop::ElementE) == 1);
}
