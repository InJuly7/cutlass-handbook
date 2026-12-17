/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.output_tile_optimal_thread_map_iterations",
  "learned": false,
  "title": "OutputTileOptimalThreadMap::Iterations · 读出尾处理每线程的分轴访问次数",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OutputTileOptimalThreadMap::Iterations": "读出尾处理每线程的分轴访问次数"
  },
  "knowledge_points": [
    "通过已学的 OutputTileThreadLayout 读取继承的输出线程图。对一个 64×64 的 warp tile，核对每线程访问 8 个行位置，每个行位置访问 1 个列向量。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.output_tile_thread_layout"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/epilogue/threadblock/fusion/visitor_2x.hpp>

int main() {
    using Tile = cutlass::gemm::GemmShape<64, 64, 32>;
    using Map = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, Tile, float, 2, 1>;
    using OutputTileOptimalThreadMap = Map::Base;
    using Iterations = OutputTileOptimalThreadMap::Iterations;
    static_assert(Iterations::kRow == 8 && Iterations::kColumn == 1);
    static_assert(Iterations::kGroup == 1 && Iterations::kCluster == 1);
}
