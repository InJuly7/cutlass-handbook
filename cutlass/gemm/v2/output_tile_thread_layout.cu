/* demo-meta
{
  "id": "cutlass.gemm.v2.output_tile_thread_layout",
  "learned": false,
  "title": "OutputTileThreadLayout · 从 CTA tile 生成尾处理线程图",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OutputTileThreadLayout": "从 CTA tile 生成尾处理线程图"
  },
  "knowledge_points": [
    "使用 128×128 的块和 64×64 的 warp。检查每条向量访问含四个 FP32 元素。"
  ],
  "prerequisites": [
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/threadblock/fusion/visitor_2x.hpp>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>

using Block = cutlass::gemm::GemmShape<128,128,32>;
using Warp = cutlass::gemm::GemmShape<64,64,32>;
int main() {
    using Map = cutlass::epilogue::threadblock::OutputTileThreadLayout<Block,Warp,float,4,1>;
    static_assert(Map::kElementsPerAccess==4);
}
