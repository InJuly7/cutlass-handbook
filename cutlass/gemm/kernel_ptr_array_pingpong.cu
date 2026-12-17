/* demo-meta
{
  "id": "cutlass.gemm.kernel_ptr_array_pingpong",
  "learned": false,
  "title": "KernelPtrArrayTmaWarpSpecializedPingpong · 对指针数组执行交替计算",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelPtrArrayTmaWarpSpecializedPingpong": "对指针数组执行交替计算"
  },
  "knowledge_points": [
    "将调度标签传给 SM90 CollectiveBuilder，验证所构造的主循环采用该调度。 A、B 布局使用指针数组形式。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cute.layout.shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
namespace cg = cutlass::gemm;

int main() {
    using Arch = cutlass::arch::Sm90;
    using Element = cutlass::half_t;
    using Row = cutlass::layout::RowMajor*;
    using Col = cutlass::layout::ColumnMajor*;
    using Tile = Shape<Int<128>,Int<128>,Int<64>>;
    using Cluster = Shape<_1,_1,_1>;
    using Schedule = cg::KernelPtrArrayTmaWarpSpecializedPingpong;
    using Main = cg::collective::CollectiveBuilder<Arch, cutlass::arch::OpClassTensorOp,
        Element, Row, 8, Element, Col, 8, float, Tile, Cluster,
        cg::collective::StageCountAuto, Schedule>::CollectiveOp;
    static_assert(std::is_same_v<typename Main::DispatchPolicy::Schedule, Schedule>);
}
