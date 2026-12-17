/* demo-meta
{
  "id": "cutlass.gemm.collective_mma_tile_shape",
  "learned": false,
  "title": "CollectiveMma::TileShape · 读回构建器传入的 M、N、K 分块形状",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "CollectiveMma::TileShape": "读回构建器传入的 M、N、K 分块形状"
  },
  "knowledge_points": [
    "用 M、N 大小不同的 Hopper 主循环验证 TileShape 保留构建时的 (128,64,64)。"
  ],
  "prerequisites": [
    "cutlass.gemm.kernel_collective_mainloop",
    "cutlass.gemm.stage_count_fixed",
    "cute.layout.size"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
using namespace cute;
namespace Gemm = cutlass::gemm;

using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using TileMNK = Shape<_128, _64, _64>;
using Cluster = Shape<_1, _1, _1>;

using Stages = Gemm::collective::StageCount<3>;
using CollectiveMma = Gemm::collective::CollectiveBuilder<Arch, Op, H, Row, 8, H, Row, 8,
    float, TileMNK, Cluster, Stages, Gemm::collective::KernelScheduleAuto>::CollectiveOp;
int main() {
    using Bound = CollectiveMma::TileShape;
    static_assert(std::is_same_v<Bound, TileMNK>);
    static_assert(size<0>(Bound{}) == 128);
    static_assert(size<1>(Bound{}) == 64);
    static_assert(size<2>(Bound{}) == 64);
}
