/* demo-meta
{
  "id": "cutlass.epilogue.collective.collective_epilogue_stride_d",
  "learned": false,
  "title": "CollectiveEpilogue::StrideD · 读取尾处理 D 的步长类型",
  "standard": "c++17",
  "section": "cutlass/epilogue/collective",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "CollectiveEpilogue::StrideD": "公开尾处理访问 D 时所用的坐标步长类型."
  },
  "knowledge_points": [
    "配置 C 为行主序、D 为列主序，核对尾处理公开的 D 步长保留自身布局."
  ],
  "prerequisites": [
    "cutlass.epilogue.collective.collective_epilogue",
    "cutlass.layout.tag_stride_c"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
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
    float, float, H, Row, 8, H, Col, 8, cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;

int main() {
    using CollectiveEpilogue = End;
    using Expected = Gemm::TagToStrideC_t<Col>;
    static_assert(std::is_same_v<CollectiveEpilogue::StrideD,Expected>);
}
