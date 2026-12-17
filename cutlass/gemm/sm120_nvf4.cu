/* demo-meta
{
  "id": "cutlass.gemm.sm120_nvf4",
  "learned": false,
  "title": "KernelTmaWarpSpecializedNvf4Sm120 · 构造矩阵乘主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelTmaWarpSpecializedNvf4Sm120": "在 SM120 对稠密 NVFP4 权重使用 TMA 协作主循环。"
  },
  "knowledge_points": [
    "核对构建结果的缩放因子类型与 NVFP4 声明匹配，并为加载分配流水线阶段。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.float_e2m1_t",
    "cutlass.numeric.nv_float4_t",
    "cutlass.gemm.sm120",
    "cutlass.gemm.block_scaled_tensor_op"
  ],
  "cuda_arch": "sm_120a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using A = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using B = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<128>, cute::Int<128>, cute::Int<256>>;
    using Cluster = cute::Shape<cute::Int<1>, cute::_1, cute::_1>;
    using Policy = cutlass::gemm::KernelTmaWarpSpecializedNvf4Sm120;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp,
        A, Row, 32, B, Col, 32, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Policy>::CollectiveOp;
    static_assert(std::is_same_v<typename Mainloop::ElementSF, typename A::ScaleFactorType>);
    static_assert(Mainloop::DispatchPolicy::Stages > 0);
}
