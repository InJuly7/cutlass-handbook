/* demo-meta
{
  "id": "cutlass.transform.regular_tile_access_iterator",
  "learned": false,
  "title": "RegularTileAccessIterator · 获取规则 tile 的共享内存向量地址",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "RegularTileAccessIterator": "获取规则 tile 的共享内存向量地址"
  },
  "knowledge_points": [
    "一个 warp 对规则 2×32 tile 的两次访问核对 lane 对应的两个位置。"
  ],
  "prerequisites": [
    "cutlass.layout.pitch_linear_layout",
    "cutlass.layout.pitch_linear_shape",
    "cutlass.transform.pitch_linear_stripmined_thread_map"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/layout/pitch_linear.h>
#include <cutlass/transform/pitch_linear_thread_map.h>
#include <cutlass/transform/threadblock/regular_tile_access_iterator_pitch_linear.h>

using Tile = cutlass::layout::PitchLinearShape<32, 2>;
using Layout = cutlass::layout::PitchLinear;
using Mapping = cutlass::transform::PitchLinearStripminedThreadMap<Tile, 32>;
using Cursor = cutlass::transform::threadblock::RegularTileAccessIterator<Tile, int, Layout, 1, Mapping>;

__global__ void check() {
    __shared__ int buffer[64];
    int lane = threadIdx.x;
    buffer[lane] = lane + 100;
    buffer[lane + 32] = lane + 200;
    __syncwarp();

    Cursor cursor({buffer, Layout(32)}, lane);
    assert((*cursor.get())[0] == lane + 100);
    ++cursor;
    assert((*cursor.get())[0] == lane + 200);
}

int main() {
    check<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
