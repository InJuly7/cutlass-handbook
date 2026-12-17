/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.shared_load_iterator_fragment",
  "learned": false,
  "title": "SharedLoadIterator::Fragment · 尾处理共享内存读取的片段类型",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SharedLoadIterator::Fragment": "尾处理共享内存读取的片段类型。"
  },
  "knowledge_points": [
    "以 32×32 tile 的紧凑线程图核对 FP32 片段容量，由列、行、组、簇四级迭代次数与向量宽度共同确定。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.shared_load_iterator",
    "cutlass.numeric.array"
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
#include <cutlass/epilogue/threadblock/shared_load_iterator.h>

int main() {
    using Tile = cutlass::gemm::GemmShape<32, 32, 32>;
    using Mapping = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, Tile, float, 2, 1>;
    using Compact = Mapping::CompactedThreadMap;
    using SharedLoadIterator = cutlass::epilogue::threadblock::SharedLoadIterator<Compact, float>;
    using Iterations = Compact::Iterations;
    constexpr int vectors = Iterations::kColumn * Iterations::kRow *
        Iterations::kGroup * Iterations::kCluster;
    static_assert(std::is_same_v<SharedLoadIterator::Fragment, cutlass::Array<float, vectors * 2>>);
}
