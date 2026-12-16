/* demo-meta
{
  "id": "cute.tensor.make_tensor",
  "learned": false,
  "title": "make_tensor · 视图与独立存储",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "primitives": {
    "make_tensor": "用指针和布局创建借用原存储的视图, 用显式元素类型和静态形状可以创建自有存储"
  },
  "knowledge_points": [
    "写 view(1,2) 修改 data[5]. 写 owned 的同一坐标不会改变 data. 借用视图的寿命受原数组限制."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    int data[6]{};
    auto shape = make_shape(_2{}, _3{});
    auto layout = make_layout(shape, make_stride(_3{}, _1{}));
    auto view = make_tensor(data + 0, layout);
    auto owned = make_tensor<int>(shape);
    view(1, 2) = 42;
    owned(1, 2) = 7;
    assert(data[5] == 42);
    assert(view(1, 2) == 42 && owned(1, 2) == 7);
}
