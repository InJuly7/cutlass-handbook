/* demo-meta
{
  "id": "cute.algorithm.clear",
  "learned": false,
  "title": "fill / clear · 初始化张量",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "primitives": {
    "fill": "将每个元素写成指定值",
    "clear": "将每个元素清零"
  },
  "knowledge_points": [
    "同一块存储先全部变成 7, 再全部变成 0."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto x = make_tensor<int>(make_shape(_3{}));
    fill(x, 7);
    for (int i = 0; i < 3; ++i) assert(x(i) == 7);
    clear(x);
    for (int i = 0; i < 3; ++i) assert(x(i) == 0);
}
