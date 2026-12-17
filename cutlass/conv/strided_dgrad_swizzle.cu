/* demo-meta
{
  "id": "cutlass.conv.strided_dgrad_swizzle",
  "learned": false,
  "title": "StridedDgradIdentityThreadblockSwizzle · 按步幅余类安排输入梯度的 CTA",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "StridedDgradIdentityThreadblockSwizzle": "按步幅余类安排输入梯度的 CTA"
  },
  "knowledge_points": [
    "对 7×9 输入和 2×2 步幅，四个起点余类各占两个 M tile。N 轴按输入通道分块。"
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
    using Grid = cutlass::conv::threadblock::StridedDgradIdentityThreadblockSwizzle<1>;
    using OP = cutlass::conv::Operator;
    cutlass::conv::Conv2dProblemSize p(
        {1,7,9,16}, {32,3,3,16}, {1,1,1,1}, {2,2}, {1,1},
        cutlass::conv::Mode::kCrossCorrelation);
    auto tile = Grid::get_tiled_shape(OP::kDgrad,p,{16,8,32},1);
    assert(tile.m()==8 && tile.n()==2 && tile.k()==1);
}
