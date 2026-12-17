/* demo-meta
{
  "id": "cutlass.transform.predicated_tile_access_iterator_add_tile_offset",
  "learned": false,
  "title": "PredicatedTileAccessIterator::add_tile_offset · 从余块推进到完整 tile",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PredicatedTileAccessIterator::add_tile_offset": "按逻辑 tile 坐标移动带谓词的访问迭代器"
  },
  "knowledge_points": [
    "沿行主序矩阵的列推进。第一步越过先处理的 16 列余块，第二步跨越完整的 32 列。"
  ],
  "prerequisites": [
    "cutlass.transform.predicated_tile_access_iterator",
    "cutlass.layout.matrix_shape",
    "cutlass.layout.row_major"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/transform/pitch_linear_thread_map.h>
#include <cutlass/transform/threadblock/predicated_tile_access_iterator.h>

using AccessTile = cutlass::MatrixShape<1, 32>;
using Row = cutlass::layout::RowMajor;
using Mapping = cutlass::transform::PitchLinearStripminedThreadMap<
    cutlass::layout::PitchLinearShape<32, 1>, 32>;
using Iterator = cutlass::transform::threadblock::PredicatedTileAccessIterator<
    AccessTile, int, Row, 1, Mapping, cutlass::AlignedArray<int, 1>>;

__global__ void check() {
    __shared__ int input[80];
    int lane = threadIdx.x;
    for (int col = lane; col < 80; col += 32) input[col] = col + 100;
    __syncwarp();

    Iterator::Params params{Row(80)};
    Iterator cursor(params, input, {1, 80}, lane);
    assert(cursor.valid() == (lane < 16));
    if (cursor.valid()) assert((*cursor.get())[0] == 100 + lane);
    cursor.PredicatedTileAccessIterator::add_tile_offset({0, 1});
    assert(cursor.valid() && (*cursor.get())[0] == 116 + lane);
    cursor.PredicatedTileAccessIterator::add_tile_offset({0, 1});
    assert(cursor.valid() && (*cursor.get())[0] == 148 + lane);
}

int main() {
    check<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
