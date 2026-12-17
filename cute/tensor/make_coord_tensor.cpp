/* demo-meta
{
  "id": "cute.tensor.make_coord_tensor",
  "learned": false,
  "title": "make_coord_tensor · 把布局输出当作张量元素",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_coord_tensor": "按布局计算索引值, 无需分配元素数组. 普通线性布局返回偏移, 坐标布局可返回坐标."
  },
  "knowledge_points": [
    "有空位的两行从 0 和 4 开始. 与坐标张量不同, 位置 (1,2) 返回标量 6."
  ],
  "prerequisites": [
    "cute.tensor.make_identity_tensor",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto grid = make_layout(make_shape(2, 3), make_stride(4, 1));
    auto offsets = make_coord_tensor(grid);
    assert(offsets(1, 0) == 4);
    assert(offsets(1, 2) == 6);
    auto ids = make_identity_tensor(make_shape(2, 3));
    auto coords = make_coord_tensor(ids.layout());
    assert(coords(1, 2) == make_coord(1, 2));
}
