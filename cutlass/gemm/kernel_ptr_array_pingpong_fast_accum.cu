/* demo-meta
{
  "id": "cutlass.gemm.kernel_ptr_array_pingpong_fast_accum",
  "learned": false,
  "title": "KernelPtrArrayTmaWarpSpecializedPingpongFP8FastAccum · 对指针数组选择快速 FP8 累加",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelPtrArrayTmaWarpSpecializedPingpongFP8FastAccum": "对指针数组选择快速 FP8 累加"
  },
  "knowledge_points": [
    "将调度标签传给 SM90 CollectiveBuilder，验证所构造的主循环采用该调度。 A、B 布局使用指针数组形式。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cute.layout.shape",
    "cute.arch.float_e4m3"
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
    using Element = cutlass::float_e4m3_t;
    using Row = cutlass::layout::RowMajor*;
    using Col = cutlass::layout::ColumnMajor*;
    using Tile = Shape<Int<128>,Int<128>,Int<128>>;
    using Cluster = Shape<_1,_1,_1>;
    using Schedule = cg::KernelPtrArrayTmaWarpSpecializedPingpongFP8FastAccum;
    using Main = cg::collective::CollectiveBuilder<Arch, cutlass::arch::OpClassTensorOp,
        Element, Row, 16, Element, Col, 16, float, Tile, Cluster,
        cg::collective::StageCountAuto, Schedule>::CollectiveOp;
    static_assert(std::is_same_v<typename Main::DispatchPolicy::Schedule, Schedule>);
}
