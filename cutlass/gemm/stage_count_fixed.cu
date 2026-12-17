/* demo-meta
{
  "id": "cutlass.gemm.stage_count_fixed",
  "learned": false,
  "title": "StageCount · 固定主循环的流水线深度",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "StageCount": "由调用者指定 Hopper mainloop 的 stage 数, 由构建器生成对应的共享存储."
  },
  "knowledge_points": [
    "分别构建 2 与 3 级的同一 mainloop. 验证策略读到指定级数, 并核对 3 级需要更多共享存储."
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.kernel_cooperative"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
using namespace cutlass::gemm;
using H = cutlass::half_t;
using TileShape = Shape<_128,_128,_64>;
using Cluster = Shape<_1,_1,_1>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;

template<int Count>
using Main = typename collective::CollectiveBuilder<cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    H, Row, 8, H, Col, 8, float, TileShape, Cluster, collective::StageCount<Count>,
    KernelTmaWarpSpecializedCooperative>::CollectiveOp;

int main() {
    static_assert(Main<2>::DispatchPolicy::Stages == 2);
    static_assert(Main<3>::DispatchPolicy::Stages == 3);
    static_assert(sizeof(Main<3>::SharedStorage) > sizeof(Main<2>::SharedStorage));
}
