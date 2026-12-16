/* demo-meta
{
  "id": "cutlass.gemm.kernel_universal",
  "learned": false,
  "title": "kernel::GemmUniversal · 组合主循环和尾处理",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "kernel::GemmUniversal": "将问题形状与两个协作组件绑定为内核类型"
  },
  "knowledge_points": [
    "四个维度依次为 M,N,K 和批次. 内核保留主循环与尾处理类型."
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
#include <cutlass/util/host_tensor.h>

using namespace cute;
using namespace cutlass::gemm;
namespace epi = cutlass::epilogue::collective;
using H = cutlass::half_t;
using Col = cutlass::layout::ColumnMajor;
using Row = cutlass::layout::RowMajor;
using TileShape = Shape<_128, _128, _64>;
using Cluster = Shape<_1, _1, _1>;
using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
constexpr int align_elems = 16 / sizeof(H);

using End = epi::CollectiveBuilder<Arch, Op, TileShape, Cluster,
    epi::EpilogueTileAuto, float, float, H, Col, align_elems,
    H, Col, align_elems, epi::EpilogueScheduleAuto>::CollectiveOp;
using Stages = collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = collective::CollectiveBuilder<Arch, Op, H, Row, align_elems,
    H, Col, align_elems, float, TileShape, Cluster, Stages,
    collective::KernelScheduleAuto>::CollectiveOp;
using Kernel = kernel::GemmUniversal<Shape<int,int,int,int>, Main, End>;

int main() {
    static_assert(std::is_same_v<Kernel::CollectiveMainloop, Main>);
    static_assert(std::is_same_v<Kernel::CollectiveEpilogue, End>);
}
