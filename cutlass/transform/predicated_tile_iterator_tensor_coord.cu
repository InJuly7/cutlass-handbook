/* demo-meta
{
  "id": "cutlass.transform.predicated_tile_iterator_tensor_coord",
  "learned": false,
  "title": "PredicatedTileIterator::TensorCoord · 读取输入迭代器的坐标类型",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PredicatedTileIterator::TensorCoord": "取得迭代器的逻辑范围和分块偏移所用的坐标类型。"
  },
  "knowledge_points": [
    "同一个 1×32 输入 tile 使用行主序布局时，迭代器公开的坐标类型是 MatrixCoord。"
  ],
  "prerequisites": [
    "cutlass.transform.predicated_tile_iterator",
    "cutlass.layout.row_major_tensor_coord",
    "cutlass.layout.matrix_coord",
    "cutlass.layout.matrix_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/layout/matrix.h>
#include <cutlass/transform/pitch_linear_thread_map.h>
#include <cutlass/transform/threadblock/predicated_tile_iterator.h>

int main() {
    using Layout = cutlass::layout::RowMajor;
    using Map = cutlass::transform::PitchLinearStripminedThreadMap<
        cutlass::layout::PitchLinearShape<32, 1>, 32>;
    using PredicatedTileIterator = cutlass::transform::threadblock::PredicatedTileIterator<
        cutlass::MatrixShape<1, 32>, float, Layout, 0, Map>;
    static_assert(std::is_same_v<PredicatedTileIterator::TensorCoord, cutlass::MatrixCoord>);
}
