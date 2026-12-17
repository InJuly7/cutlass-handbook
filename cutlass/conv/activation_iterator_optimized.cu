/* demo-meta
{
  "id": "cutlass.conv.activation_iterator_optimized",
  "learned": false,
  "title": "Conv2dFpropActivationTileAccessIteratorOptimized · 激活预计算迭代器的适用条件",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Conv2dFpropActivationTileAccessIteratorOptimized": "激活预计算迭代器的适用条件"
  },
  "knowledge_points": [
    "检查 8 元素向量访问要求输入通道可整除 8。优化迭代器限制滤波器两轴均不超过 32。"
  ],
  "prerequisites": [
    "cutlass.conv.conv2d_size",
    "cutlass.gemm.gemm_shape",
    "cutlass.conv.iterator_algorithm",
    "cutlass.gemm.status",
    "cutlass.conv.tensor_nhwc",
    "cutlass.gemm.can_implement",
    "cutlass.conv.mode",
    "cutlass.numeric.half_t",
    "cutlass.layout.pitch_linear_shape",
    "cutlass.transform.pitch_linear_stripmined_thread_map"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/threadblock/conv2d_fprop_activation_tile_access_iterator_optimized.h>
#include <cutlass/transform/pitch_linear_thread_map.h>

int main() {
    using Map = cutlass::transform::PitchLinearStripminedThreadMap<cutlass::layout::PitchLinearShape<32,64>,32,8>;
    using Iter = cutlass::conv::threadblock::Conv2dFpropActivationTileAccessIteratorOptimized<
        cutlass::gemm::GemmShape<64,64,32>,cutlass::half_t,cutlass::layout::TensorNHWC,Map>;
    using Algorithm = cutlass::conv::IteratorAlgorithm;
    using Status = cutlass::Status;
    static_assert(Iter::kIteratorAlgorithm==Algorithm::kOptimized);
    cutlass::conv::Conv2dProblemSize p(
        {1,64,64,16},{32,3,3,16},{0,0,0,0},{1,1},{1,1},
        cutlass::conv::Mode::kCrossCorrelation);
    assert(Iter::can_implement(p)==Status::kSuccess);
    p.C=12;
    assert(Iter::can_implement(p)==Status::kErrorInvalidProblem);
    p.C=16;
    p.R=33;
    assert(Iter::can_implement(p)==Status::kErrorNotSupported);
}
