/* demo-meta
{
  "id": "cutlass.transform.predicated_tile_iterator",
  "learned": false,
  "title": "PredicatedTileIterator · 用边界谓词加载和存回片段",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PredicatedTileIterator": "用边界谓词加载和存回片段"
  },
  "knowledge_points": [
    "一个 warp 访问宽度为 19 的逻辑张量，逐项核对 19 个有效元素及 13 个保持原值的越界槽。"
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
#include <cutlass/transform/threadblock/predicated_tile_iterator.h>

using Tile = cutlass::layout::PitchLinearShape<32, 1>;
using Layout = cutlass::layout::PitchLinear;
using Map = cutlass::transform::PitchLinearStripminedThreadMap<Tile, 32>;

using Iterator = cutlass::transform::threadblock::PredicatedTileIterator<Tile, int, Layout, 1, Map>;

__global__ void transfer(int* source, int* output) {
    Iterator::Params parameters{Layout(32)};
    Iterator load(parameters, source, {19, 1}, threadIdx.x);
    Iterator store(parameters, output, {19, 1}, threadIdx.x);
    Iterator::Fragment fragment{};
    load.load(fragment);
    store.store(fragment);
}

int main() {
    int* buffers;
    auto status = cudaMallocManaged(&buffers, 64 * sizeof(int));
    assert(status == cudaSuccess);
    int* source = buffers;
    int* output = buffers + 32;
    for (int i = 0; i < 32; ++i) {
        source[i] = 3 * i + 1;
        output[i] = -1;
    }
    transfer<<<1, 32>>>(source, output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) assert(output[i] == (i < 19 ? source[i] : -1));
    status = cudaFree(buffers);
    assert(status == cudaSuccess);
}
