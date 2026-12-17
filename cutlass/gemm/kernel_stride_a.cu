/* demo-meta
{
  "id": "cutlass.gemm.kernel_stride_a",
  "learned": false,
  "title": "GemmUniversal::StrideA · 取得 A 的内核步长类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversal::StrideA": "取得 A 的内核步长类型"
  },
  "knowledge_points": [
    "以 M、K、批次 为坐标顺序构造紧密步长，分别检查三个轴的元素偏移。"
  ],
  "prerequisites": [
    "cutlass.gemm.kernel_universal",
    "cutlass.layout.make_cute_packed_stride",
    "cute.layout.make_shape",
    "cute.layout.get"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
using namespace cute;
namespace Gemm = cutlass::gemm;
namespace Epi = cutlass::epilogue::collective;

using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using TileMNK = Shape<_128, _64, _64>;
using Cluster = Shape<_1, _1, _1>;
using Problem = Shape<int, int, int, int>;

using End = Epi::CollectiveBuilder<Arch, Op, TileMNK, Cluster, Epi::EpilogueTileAuto,
    float, float, H, Row, 8, H, Col, 8, Epi::EpilogueScheduleAuto>::CollectiveOp;
using Stages = Gemm::collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = Gemm::collective::CollectiveBuilder<Arch, Op, H, Row, 8, H, Row, 8,
    float, TileMNK, Cluster, Stages, Gemm::collective::KernelScheduleAuto>::CollectiveOp;
using GemmUniversal = Gemm::kernel::GemmUniversal<Problem, Main, End>;

int main() {
    using Bound = GemmUniversal::StrideA;
    auto stride = cutlass::make_cute_packed_stride(Bound{}, make_shape(5, 11, 3));
    assert(get<0>(stride) == 11 && get<1>(stride) == 1);
    assert(get<2>(stride) == 55);
}
