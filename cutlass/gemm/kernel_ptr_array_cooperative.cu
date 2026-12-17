/* demo-meta
{
  "id": "cutlass.gemm.kernel_ptr_array_cooperative",
  "learned": false,
  "title": "KernelPtrArrayTmaWarpSpecializedCooperative · 为异形问题选择指针数组主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelPtrArrayTmaWarpSpecializedCooperative": "指示 Hopper 主循环从指针数组和逐组 stride 取得 A/B, 使用协作的 warpgroup 调度."
  },
  "knowledge_points": [
    "构建由指针布局标签驱动的 mainloop. 静态核对所选策略及 A/B 步长的指针表示."
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.kernel_cooperative",
    "cutlass.gemm.stage_auto"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
using namespace cutlass::gemm;
using H = cutlass::half_t;
using TileShape = Shape<_128,_128,_64>;
using Cluster = Shape<_1,_1,_1>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Policy = KernelPtrArrayTmaWarpSpecializedCooperative;
using Main = collective::CollectiveBuilder<cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    H, Row*, 8, H, Col*, 8, float, TileShape, Cluster, collective::StageCountAuto, Policy>::CollectiveOp;

int main() {
    static_assert(std::is_same_v<Main::DispatchPolicy::Schedule, Policy>);
    static_assert(std::is_pointer_v<Main::StrideA> && std::is_pointer_v<Main::StrideB>);
}
