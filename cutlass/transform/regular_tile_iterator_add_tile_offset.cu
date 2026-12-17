/* demo-meta
{
  "id": "cutlass.transform.regular_tile_iterator_add_tile_offset",
  "learned": false,
  "title": "RegularTileIterator::add_tile_offset · 沿连续和跨距坐标移动规则 tile",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "RegularTileIterator::add_tile_offset": "沿连续和跨距坐标移动规则 tile"
  },
  "knowledge_points": [
    "一个 warp 在行距 64 的共享内存中移动一个 2×32 tile，再倒退复位并核对读取值。"
  ],
  "prerequisites": [
    "cutlass.transform.regular_tile_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/layout/pitch_linear.h>
#include <cutlass/transform/pitch_linear_thread_map.h>
#include <cutlass/transform/threadblock/regular_tile_iterator_pitch_linear.h>

using Tile = cutlass::layout::PitchLinearShape<32, 2>;
using Layout = cutlass::layout::PitchLinear;
using Mapping = cutlass::transform::PitchLinearStripminedThreadMap<Tile, 32>;
using Cursor = cutlass::transform::threadblock::RegularTileIterator<Tile, int, Layout, 1, Mapping>;

__global__ void check() {
    __shared__ int buffer[4 * 64];
    int lane = threadIdx.x;
    for (int i = lane; i < 4 * 64; i += 32) buffer[i] = i + 100;
    __syncwarp();

    Cursor cursor({buffer, Layout(64)}, lane);
    cursor.RegularTileIterator::add_tile_offset({1, 1});
    Cursor::Fragment tile{};
    cursor.load(tile);
    assert(tile[0] == lane + 260 && tile[1] == lane + 324);
    cursor.RegularTileIterator::add_tile_offset({-1, -1});
    cursor.load(tile);
    assert(tile[0] == lane + 100 && tile[1] == lane + 164);
}

int main() {
    check<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
