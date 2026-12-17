/* demo-meta
{
  "id": "cutlass.gemm.sm120_sparse_nvf4",
  "learned": false,
  "title": "KernelSparseTmaWarpSpecializedNvf4Sm120 · 构造 SM120 稀疏主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelSparseTmaWarpSpecializedNvf4Sm120": "为 NVFP4 分块缩放 选择专用 TMA 稀疏主循环。"
  },
  "knowledge_points": [
    "实例化单 CTA 主循环，核对稀疏元数据元素的位宽。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.float_e2m1_t",
    "cutlass.numeric.nv_float4_t",
    "cutlass.gemm.sm120",
    "cutlass.gemm.op_class_block_scaled_sparse_tensor_op"
  ],
  "cuda_arch": "sm_120a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using A = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using B = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<128>, cute::Int<128>, cute::Int<256>>;
    using Cluster = cute::Shape<cute::Int<1>, cute::_1, cute::_1>;
    using Schedule = cutlass::gemm::KernelSparseTmaWarpSpecializedNvf4Sm120;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledSparseTensorOp,
        A, Row, 64, B, Col, 32, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Schedule>::CollectiveOp;
    static_assert(sizeof(typename Mainloop::ElementE) == 1);
}
