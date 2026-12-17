/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.output_predicated_tile_iterator_elements_per_access",
  "learned": false,
  "title": "OutputTileIterator::kElementsPerAccess · 读取尾处理输出的向量长度",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OutputTileIterator::kElementsPerAccess": "读取尾处理输出迭代器每次向量访问覆盖的元素数"
  },
  "knowledge_points": [
    "向输出迭代器传入每次访问 4 个 FP32 元素的线程图，核对迭代器公开的元素数和对应的 16 字节对齐粒度。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.output_predicated_tile_iterator_thread_map"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/epilogue/threadblock/fusion/visitor_2x.hpp>
#include <cutlass/epilogue/threadblock/predicated_tile_iterator.h>

int main() {
    using Tile = cutlass::gemm::GemmShape<64, 64, 32>;
    using Map = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, Tile, float, 4, 1>;
    using OutputTileIterator = cutlass::epilogue::threadblock::PredicatedTileIterator<Map, float>;
    static_assert(OutputTileIterator::kElementsPerAccess == Map::kElementsPerAccess);
    static_assert(OutputTileIterator::kElementsPerAccess == 4);
    static_assert(OutputTileIterator::kElementsPerAccess * sizeof(float) == 16);
}
