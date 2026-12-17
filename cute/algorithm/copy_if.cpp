/* demo-meta
{
  "id": "cute.algorithm.copy_if",
  "learned": false,
  "title": "copy_if · 逐元素控制写入",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "copy_if": "只在谓词为真时复制对应元素, 其余目标位置保持原值"
  },
  "knowledge_points": [
    "目标初值为 -1. 中间的谓词为假, 对应位置仍是 -1, 不会自动补零."
  ],
  "prerequisites": [
    "cute.algorithm.copy"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto shape = make_shape(_3{});
    auto x = make_tensor<int>(shape);
    auto y = make_tensor<int>(shape);
    auto mask = make_tensor<bool>(shape);
    fill(x, 5);
    fill(y, -1);
    mask(0) = true;
    mask(1) = false;
    mask(2) = true;
    copy_if(mask, x, y);
    assert(y(0) == 5 && y(1) == -1 && y(2) == 5);
}
