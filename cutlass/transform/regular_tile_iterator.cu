/* demo-meta
{
  "id": "cutlass.transform.regular_tile_iterator",
  "learned": false,
  "title": "RegularTileIterator · 用一个 warp 在规则 tile 与共享内存之间传入传出片段",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "RegularTileIterator": "用一个 warp 在规则 tile 与共享内存之间传入传出片段"
  },
  "knowledge_points": [
    "每个 lane 写两行中的一个元素。逐项核对整块 64 个已知有效的位置，覆盖片段的存和取。"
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
#include <cutlass/transform/threadblock/regular_tile_iterator_pitch_linear.h>

using Tile = cutlass::layout::PitchLinearShape<32, 2>;
using Layout = cutlass::layout::PitchLinear;
using Mapping = cutlass::transform::PitchLinearStripminedThreadMap<Tile, 32>;
using Iterator = cutlass::transform::threadblock::RegularTileIterator<Tile, int, Layout, 1, Mapping>;

__global__ void round_trip(int* output) {
    __shared__ int tile[64];
    int lane = threadIdx.x;
    Iterator iterator({tile, Layout(32)}, lane);
    Iterator::Fragment fragment{};
    fragment[0] = lane + 7;
    fragment[1] = 100 + lane;
    iterator.store(fragment);
    __syncwarp();
    Iterator reader({tile, Layout(32)}, (lane + 1) % 32);
    reader.load(fragment);
    output[lane] = fragment[0];
    output[lane + 32] = fragment[1];
}

int main() {
    int* output;
    auto status = cudaMallocManaged(&output, 64 * sizeof(int));
    assert(status == cudaSuccess);
    round_trip<<<1, 32>>>(output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane) {
        assert(output[lane] == (lane + 1) % 32 + 7);
        assert(output[lane + 32] == (lane + 1) % 32 + 100);
    }
    status = cudaFree(output);
    assert(status == cudaSuccess);
}
