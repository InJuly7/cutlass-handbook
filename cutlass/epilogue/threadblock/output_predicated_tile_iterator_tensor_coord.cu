/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.output_predicated_tile_iterator_tensor_coord",
  "learned": false,
  "title": "OutputTileIterator::TensorCoord · 读取输出迭代器接收的矩阵坐标",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OutputTileIterator::TensorCoord": "读取输出迭代器接收的矩阵坐标"
  },
  "knowledge_points": [
    "用静态断言核对构造后的类型。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_coord",
    "cutlass.epilogue.threadblock.output_predicated_tile_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/arch/memory.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/threadblock/fusion/visitor_2x.hpp>
#include <cutlass/epilogue/threadblock/predicated_tile_iterator.h>

int main() {
    using Tile = cutlass::gemm::GemmShape<32, 32, 32>;
    using Map = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, Tile, float, 2, 1>;
    using OutputTileIterator = cutlass::epilogue::threadblock::PredicatedTileIterator<Map, float>;
    static_assert(std::is_same_v<OutputTileIterator::TensorCoord, cutlass::MatrixCoord>);
}
