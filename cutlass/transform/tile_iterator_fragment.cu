/* demo-meta
{
  "id": "cutlass.transform.tile_iterator_fragment",
  "learned": false,
  "title": "PredicatedTileIterator::Fragment · 保存一次迭代中线程读取的完整片段",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PredicatedTileIterator::Fragment": "保存一次迭代中线程读取的完整片段"
  },
  "knowledge_points": [
    "一个 warp 传输四行。每个线程的 Fragment 保存四次双元素读取，边界外的行和列保持哨兵值。"
  ],
  "prerequisites": [
    "cutlass.transform.predicated_tile_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/layout/pitch_linear.h>
#include <cutlass/transform/pitch_linear_thread_map.h>
#include <cutlass/transform/threadblock/predicated_tile_iterator.h>

using Tile = cutlass::layout::PitchLinearShape<64, 4>;
using Layout = cutlass::layout::PitchLinear;
using Mapping = cutlass::transform::PitchLinearStripminedThreadMap<Tile, 32, 2>;
using PredicatedTileIterator = cutlass::transform::threadblock::PredicatedTileIterator<
    Tile, int, Layout, 1, Mapping>;
using Fragment = PredicatedTileIterator::Fragment;
static_assert(Fragment::kElements == 8);

__global__ void transfer(int* src, int* dst) {
    PredicatedTileIterator::Params params{Layout(64)};
    PredicatedTileIterator input(params, src, {58, 3}, threadIdx.x);
    PredicatedTileIterator output(params, dst, {58, 3}, threadIdx.x);
    Fragment data{};
    input.load(data);
    output.store(data);
}

int main() {
    int* buffer;
    const auto allocated = cudaMallocManaged(&buffer, 512 * sizeof(int));
    assert(allocated == cudaSuccess);
    int* output = buffer + 256;
    for (int i = 0; i < 256; ++i) {
        buffer[i] = i * 7 + 5;
        output[i] = -91;
    }
    transfer<<<1, 32>>>(buffer, output);
    const auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 256; ++i)
        assert(output[i] == (i / 64 < 3 && i % 64 < 58 ? buffer[i] : -91));
    const auto freed = cudaFree(buffer);
    assert(freed == cudaSuccess);
}
