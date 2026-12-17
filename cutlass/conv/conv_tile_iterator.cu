/* demo-meta
{
  "id": "cutlass.conv.conv_tile_iterator",
  "learned": false,
  "title": "cutlass::conv::threadblock::TileIterator · 将访问迭代器封装成线程片段迭代器",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::conv::threadblock::TileIterator": "将访问迭代器封装成线程片段迭代器"
  },
  "knowledge_points": [
    "从 NHWC 激活访问迭代器生成 TileIterator。其片段元素数等于线程图的迭代次数乘向量宽度。"
  ],
  "prerequisites": [
    "cutlass.conv.activation_iterator_analytic",
    "cutlass.gemm.gemm_shape",
    "cutlass.conv.tensor_nhwc",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/arch/memory.h>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/threadblock/conv2d_tile_iterator.h>
#include <cutlass/conv/threadblock/conv2d_fprop_activation_tile_access_iterator_analytic.h>
#include <cutlass/transform/pitch_linear_thread_map.h>

int main() {
    using Map = cutlass::transform::PitchLinearStripminedThreadMap<cutlass::layout::PitchLinearShape<32,64>,32,8>;
    using Access = cutlass::conv::threadblock::Conv2dFpropActivationTileAccessIteratorAnalytic<
        cutlass::gemm::GemmShape<64,64,32>,cutlass::half_t,cutlass::layout::TensorNHWC,Map>;
    using Iter = cutlass::conv::threadblock::TileIterator<Access>;
    static_assert(Iter::Fragment::kElements==Map::Iterations::kCount*8);
    static_assert(std::is_same_v<typename Iter::TileAccessIterator,Access>);
}
