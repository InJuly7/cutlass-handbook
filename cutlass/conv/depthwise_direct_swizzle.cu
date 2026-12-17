/* demo-meta
{
  "id": "cutlass.conv.depthwise_direct_swizzle",
  "learned": false,
  "title": "DepthwiseDirect2dConvIdentityThreadblockSwizzle · 按深度卷积的通道分组安排 CTA",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DepthwiseDirect2dConvIdentityThreadblockSwizzle": "按深度卷积的通道分组安排 CTA"
  },
  "knowledge_points": [
    "直接卷积 swizzle 将 M 轴网格固定为 1。32 个输出通道以每块 8 个切成 4 块。"
  ],
  "prerequisites": [
    "cutlass.conv.conv2d_size",
    "cutlass.conv.mode",
    "cutlass.conv.operator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/threadblock/threadblock_swizzle.h>

int main() {
    using Grid = cutlass::conv::threadblock::DepthwiseDirect2dConvIdentityThreadblockSwizzle<1>;
    using OP = cutlass::conv::Operator;
    cutlass::conv::Conv2dProblemSize p(
        {1,7,9,16}, {32,3,3,16}, {1,1,1,1}, {2,2}, {1,1},
        cutlass::conv::Mode::kCrossCorrelation);
    auto tile = Grid::get_tiled_shape(OP::kFprop,p,{16,8,32},1);
    assert(tile.m()==1 && tile.n()==4 && tile.k()==1);
}
