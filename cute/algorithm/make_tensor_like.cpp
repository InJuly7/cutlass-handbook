/* demo-meta
{
  "id": "cute.algorithm.make_tensor_like",
  "learned": false,
  "title": "make_tensor_like · 为带空位的视图创建紧凑副本",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_tensor_like": "按已有张量的形状和布局特征创建独立的紧凑存储"
  },
  "knowledge_points": [
    "原视图有 6 个元素但跨度为 7. 新张量有 6 个元素, 跨度也是 6. 复制后清空源不会影响目标."
  ],
  "prerequisites": [
    "cute.algorithm.copy",
    "cute.layout.cosize"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    int storage[7]{};
    auto layout = make_layout(make_shape(_2{}, _3{}), make_stride(_4{}, _1{}));
    auto src = make_tensor(storage + 0, layout);
    auto tmp = make_tensor_like(src);
    static_assert(size(src) == size(tmp));
    static_assert(cosize(src.layout()) == 7);
    static_assert(cosize(tmp.layout()) == 6);
    fill(src, 8);
    copy(src, tmp);
    clear(src);
    assert(tmp(1, 2) == 8 && src(1, 2) == 0);
}
