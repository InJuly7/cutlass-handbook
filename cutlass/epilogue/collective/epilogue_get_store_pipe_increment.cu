/* demo-meta
{
  "id": "cutlass.epilogue.collective.epilogue_get_store_pipe_increment",
  "learned": false,
  "title": "CollectiveEpilogue::get_store_pipe_increment · 按尾处理子块数推进写回 D流水线",
  "standard": "c++17",
  "section": "cutlass/epilogue/collective",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "CollectiveEpilogue::get_store_pipe_increment": "返回一个 CTA 的 M、N 面分成的尾处理子块数，供写回 D流水线按块推进。"
  },
  "knowledge_points": [
    "用 64×32 的尾处理子块，对照 128×64 和 64×64 两个 CTA 形状。普通与指针数组尾处理分别得到 4 和 2。"
  ],
  "prerequisites": [
    "cutlass.epilogue.collective.collective_epilogue",
    "cutlass.gemm.ptr_array_tma_warp_specialized_pingpong"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;
namespace Epi = cutlass::epilogue::collective;
using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Block = Shape<_128, _64, _64>;
using Cluster = Shape<_1, _1, _1>;
using Subtile = Shape<_64, _32>;
using CollectiveEpilogue = Epi::CollectiveBuilder<Arch, Op, Block, Cluster, Subtile,
    float, float, Half, Row, 8, Half, Row, 8, cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using PtrArray = Epi::CollectiveBuilder<Arch, Op, Block, Cluster, Subtile,
    float, float, Half, Row*, 8, Half, Row*, 8, cutlass::epilogue::PtrArrayTmaWarpSpecializedPingpong>::CollectiveOp;

int main() {
    static_assert(CollectiveEpilogue::get_store_pipe_increment(Block{}) == 4);
    static_assert(PtrArray::get_store_pipe_increment(Block{}) == 4);
    static_assert(CollectiveEpilogue::get_store_pipe_increment(Shape<_64, _64, _128>{}) == 2);
    static_assert(PtrArray::get_store_pipe_increment(Shape<_64, _64, _128>{}) == 2);
}
