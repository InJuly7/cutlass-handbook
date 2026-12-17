/* demo-meta
{
  "id": "cute.algorithm.fill",
  "learned": false,
  "title": "fill · 写入同一个值",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "fill": "将每个元素写成指定值"
  },
  "knowledge_points": [
    "每个位置都变为 7."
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
}
