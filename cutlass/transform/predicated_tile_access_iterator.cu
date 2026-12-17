/* demo-meta
{
  "id": "cutlass.transform.predicated_tile_access_iterator",
  "learned": false,
  "title": "PredicatedTileAccessIterator · 按有效谓词取地址并访问连续向量",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PredicatedTileAccessIterator": "按有效谓词取地址并访问连续向量"
  },
  "knowledge_points": [
    "单 warp 逐 lane 检查谓词后读取向量地址，只允许 19 个有效访问写出结果。"
  ],
  "prerequisites": [
    "cutlass.layout.pitch_linear_layout",
    "cutlass.layout.pitch_linear_shape",
    "cutlass.transform.pitch_linear_stripmined_thread_map",
    "cutlass.numeric.aligned_array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/layout/pitch_linear.h>
#include <cutlass/transform/pitch_linear_thread_map.h>
#include <cutlass/transform/threadblock/predicated_tile_access_iterator.h>

using Tile = cutlass::layout::PitchLinearShape<32, 1>;
using Layout = cutlass::layout::PitchLinear;
using Map = cutlass::transform::PitchLinearStripminedThreadMap<Tile, 32>;

using Iterator = cutlass::transform::threadblock::PredicatedTileAccessIterator<
    Tile, int, Layout, 1, Map, cutlass::AlignedArray<int, 1>>;

__global__ void transfer(int* source, int* output) {
    Iterator::Params parameters{Layout(32)};
    Iterator input(parameters, source, {19, 1}, threadIdx.x);
    if (input.valid()) output[threadIdx.x] = (*input.get())[0];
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
