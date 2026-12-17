/* demo-meta
{
  "id": "cutlass.conv.conv_tile_iterator_fragment",
  "learned": false,
  "title": "TileIterator::Fragment · 卷积输入 tile 的线程片段类型",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TileIterator::Fragment": "卷积输入 tile 的线程片段类型。"
  },
  "knowledge_points": [
    "以 64×32 卷积输入 tile 核对每线程片段容量。片段包含每次向量访问的所有 FP16 元素。"
  ],
  "prerequisites": [
    "cutlass.conv.conv_tile_iterator",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/arch/memory.h>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/threadblock/conv2d_tile_iterator.h>
#include <cutlass/conv/threadblock/conv2d_fprop_activation_tile_access_iterator_analytic.h>
#include <cutlass/transform/pitch_linear_thread_map.h>

int main() {
    using Map = cutlass::transform::PitchLinearStripminedThreadMap<
        cutlass::layout::PitchLinearShape<32, 64>, 32, 8>;
    using Access = cutlass::conv::threadblock::Conv2dFpropActivationTileAccessIteratorAnalytic<
        cutlass::gemm::GemmShape<64, 64, 32>, cutlass::half_t, cutlass::layout::TensorNHWC, Map>;
    using TileIterator = cutlass::conv::threadblock::TileIterator<Access>;
    static_assert(std::is_same_v<TileIterator::Fragment, cutlass::Array<cutlass::half_t, 64>>);
    static_assert(Map::Iterations::kCount * Map::kElementsPerAccess == 64);
}
