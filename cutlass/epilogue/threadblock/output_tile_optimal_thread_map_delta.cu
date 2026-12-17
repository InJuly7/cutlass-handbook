/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.output_tile_optimal_thread_map_delta",
  "learned": false,
  "title": "OutputTileOptimalThreadMap::Delta · 读取尾处理向量访问的坐标步距",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OutputTileOptimalThreadMap::Delta": "读取尾处理向量访问的坐标步距"
  },
  "knowledge_points": [
    "一个 warp 覆盖 128 列。每个 lane 访问两个相隔 64 列的双元素向量，核对第 0 和第 31 个 lane 的第二个向量起点。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.output_tile_optimal_thread_map_iterations"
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
    using Tile = cutlass::gemm::GemmShape<64, 128, 32>;
    using Map = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, Tile, float, 2, 1>;
    using OutputTileOptimalThreadMap = Map::Base;
    using Iterations = OutputTileOptimalThreadMap::Iterations;
    using Delta = OutputTileOptimalThreadMap::Delta;
    static_assert(Iterations::kColumn == 2 && Delta::kColumn == 64 && Delta::kRow == 1);
    constexpr int first_lane_column = 0;
    constexpr int last_lane_column = 31 * Map::kElementsPerAccess;
    static_assert(first_lane_column + Delta::kColumn == 64);
    static_assert(last_lane_column + Delta::kColumn == 126);
    static_assert(last_lane_column + Delta::kColumn + Map::kElementsPerAccess == 128);
}
