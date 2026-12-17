/* demo-meta
{
  "id": "cutlass.conv.activation_iterator_optimized_thread_map",
  "learned": false,
  "title": "Conv2dFpropActivationTileAccessIteratorOptimized::ThreadMap · 取回卷积激活迭代器的线程映射",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Conv2dFpropActivationTileAccessIteratorOptimized::ThreadMap": "取回卷积激活迭代器的线程映射"
  },
  "knowledge_points": [
    "从激活迭代器读取公开类型 ThreadMap，核对它与构造时传入的线程图类型相同。"
  ],
  "prerequisites": [
    "cutlass.conv.activation_iterator_optimized"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/threadblock/conv2d_fprop_activation_tile_access_iterator_optimized.h>
#include <cutlass/transform/pitch_linear_thread_map.h>

int main() {
    using Tile = cutlass::layout::PitchLinearShape<32, 64>;
    using Map = cutlass::transform::PitchLinearStripminedThreadMap<Tile, 32, 8>;
    using Conv2dFpropActivationTileAccessIteratorOptimized =
        cutlass::conv::threadblock::Conv2dFpropActivationTileAccessIteratorOptimized<
            cutlass::gemm::GemmShape<64, 64, 32>, cutlass::half_t, cutlass::layout::TensorNHWC, Map>;
    static_assert(std::is_same_v<Conv2dFpropActivationTileAccessIteratorOptimized::ThreadMap, Map>);
}
