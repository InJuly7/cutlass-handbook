/* demo-meta
{
  "id": "cutlass.conv.activation_iterator_optimized_access_type",
  "learned": false,
  "title": "Conv2dFpropActivationTileAccessIteratorOptimized::AccessType · 读取激活迭代器的单次访问类型",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Conv2dFpropActivationTileAccessIteratorOptimized::AccessType": "读取激活迭代器的单次访问类型。"
  },
  "knowledge_points": [
    "线程图为每线程安排八个 FP16 元素。默认一次访问八个元素，显式使用四元素类型时拆成两次访问。"
  ],
  "prerequisites": [
    "cutlass.conv.activation_iterator_optimized_thread_map",
    "cutlass.transform.tile_access_iterator_access_type"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/threadblock/conv2d_fprop_activation_tile_access_iterator_optimized.h>
#include <cutlass/transform/pitch_linear_thread_map.h>

template<class Conv2dFpropActivationTileAccessIteratorOptimized, class Vector, int Accesses>
constexpr void verify_access() {
    static_assert(std::is_same_v<typename Conv2dFpropActivationTileAccessIteratorOptimized::AccessType, Vector>);
    static_assert(Conv2dFpropActivationTileAccessIteratorOptimized::kAccessesPerVector == Accesses);
}

int main() {
    using Tile = cutlass::gemm::GemmShape<64, 64, 32>;
    using Layout = cutlass::layout::TensorNHWC;
    using Half = cutlass::half_t;
    using Map = cutlass::transform::PitchLinearStripminedThreadMap<
        cutlass::layout::PitchLinearShape<32, 64>, 32, 8>;
    using Full = cutlass::AlignedArray<Half, 8>;
    using HalfWidth = cutlass::AlignedArray<Half, 4>;
    using Default = cutlass::conv::threadblock::Conv2dFpropActivationTileAccessIteratorOptimized<Tile, Half, Layout, Map>;
    using Narrow = cutlass::conv::threadblock::Conv2dFpropActivationTileAccessIteratorOptimized<Tile, Half, Layout, Map, HalfWidth>;
    verify_access<Default, Full, 1>();
    verify_access<Narrow, HalfWidth, 2>();
}
