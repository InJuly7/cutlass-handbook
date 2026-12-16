/* demo-meta
{
  "id": "cute.algorithm.copy",
  "learned": false,
  "title": "copy / make_fragment_like · 分配片段与复制数据",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "primitives": {
    "copy": "把源张量的元素写入目标张量",
    "make_fragment_like": "按输入张量的形状和元素类型创建独立片段, 不自动复制值"
  },
  "knowledge_points": [
    "copy 之后清空源, 目标仍为 5. 这和指针视图共享写入的行为不同."
  ],
  "prerequisites": [
    "cute.algorithm.clear"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto x = make_tensor<int>(make_shape(_3{}));
    fill(x, 5);
    auto y = make_fragment_like(x);
    copy(x, y);
    clear(x);
    for (int i = 0; i < 3; ++i) assert(y(i) == 5);
}
