/* demo-meta
{
  "id": "cutlass.conv.tensor_nhwc_shape",
  "learned": false,
  "title": "TensorNHWCShape · 在编译期记录 N、H、W、C 各轴大小",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorNHWCShape": "在编译期记录 N、H、W、C 各轴大小"
  },
  "knowledge_points": [
    "核对 N×H×W 共有 24 个位置，每个位置含 8 个通道，总共 192 个元素。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/convolution.h>

int main() {
    using Tile = cutlass::conv::TensorNHWCShape<2,3,4,8>;
    static_assert(Tile::kN==2 && Tile::kH==3 && Tile::kW==4 && Tile::kC==8);
    static_assert(Tile::kNHW==24 && Tile::kCount==192);
}
