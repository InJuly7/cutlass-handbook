/* demo-meta
{
  "id": "cutlass.gemm.v2.gemm_splitk_horizontal_threadblock_swizzle",
  "learned": false,
  "title": "GemmSplitKHorizontalThreadblockSwizzle · 按 N 轴优先映射线程块",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmSplitKHorizontalThreadblockSwizzle": "逻辑切分为 (M,N,K)，CUDA 网格将 N 映射到 x，M 映射到 y，K 切片映射到 z。"
  },
  "knowledge_points": [
    "对非方形矩阵和四个 K 分区核对网格形状，并用每块一个 warp 逐项校验设备端映射。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.gemm_horizontal_threadblock_swizzle",
    "cutlass.layout.gemm_coord"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

using Schedule = cutlass::gemm::threadblock::GemmSplitKHorizontalThreadblockSwizzle;

__global__ void verify(cutlass::gemm::GemmCoord tiled) {
    const auto tile = Schedule::get_tile_offset(0);
    assert(tile.m() == int(blockIdx.y));
    assert(tile.n() == int(blockIdx.x));
    assert(tile.k() == int(blockIdx.z));
}

int main() {
    auto tiled = Schedule::get_tiled_shape({129, 65, 128}, {64, 64, 32}, 4);
    assert(tiled.m() == 3 && tiled.n() == 2 && tiled.k() == 4);
    const auto grid = Schedule::get_grid_shape(tiled);
    assert(grid.x == 2 && grid.y == 3 && grid.z == 4);
    assert(Schedule::get_log_tile(tiled) == 0);
    verify<<<grid, 32>>>(tiled);
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
