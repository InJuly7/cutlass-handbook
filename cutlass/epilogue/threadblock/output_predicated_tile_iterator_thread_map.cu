/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.output_predicated_tile_iterator_thread_map",
  "learned": false,
  "title": "OutputTileIterator::ThreadMap · 取回尾处理输出迭代器的线程图",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OutputTileIterator::ThreadMap": "取回尾处理输出迭代器的线程图"
  },
  "knowledge_points": [
    "从输出迭代器读取公开类型 ThreadMap，核对它与构造时传入的线程图类型相同。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.output_predicated_tile_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/epilogue/threadblock/fusion/visitor_2x.hpp>
#include <cutlass/epilogue/threadblock/predicated_tile_iterator.h>

int main() {
    using Tile = cutlass::gemm::GemmShape<64, 64, 32>;
    using Map = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, Tile, float, 2, 1>;
    using OutputTileIterator = cutlass::epilogue::threadblock::PredicatedTileIterator<Map, float>;
    static_assert(std::is_same_v<OutputTileIterator::ThreadMap, Map>);
}
