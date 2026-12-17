/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.output_iterator_fragment",
  "learned": false,
  "title": "OutputTileIterator::Fragment · 读取尾处理线程图决定的输出片段类型",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OutputTileIterator::Fragment": "读取尾处理线程图决定的输出片段类型"
  },
  "knowledge_points": [
    "每个线程的输出片段包含列、行、组和簇迭代的全部元素。逐项核对片段容量与线程图一致。"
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
#include <cutlass/arch/memory.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/threadblock/fusion/visitor_2x.hpp>
#include <cutlass/epilogue/threadblock/predicated_tile_iterator.h>

int main() {
    using Tile = cutlass::gemm::GemmShape<32, 32, 32>;
    using Mapping = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, Tile, float, 2, 1>;
    using OutputTileIterator = cutlass::epilogue::threadblock::PredicatedTileIterator<Mapping, float>;
    using Slots = Mapping::Iterations;
    using Data = OutputTileIterator::Fragment;
    constexpr int count = Slots::kColumn * Slots::kRow * Slots::kGroup * Slots::kCluster;
    static_assert(Data::kElements == count * Mapping::kElementsPerAccess);
    static_assert(sizeof(Data) == Data::kElements * sizeof(float));
}
