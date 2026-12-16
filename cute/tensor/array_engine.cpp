/* demo-meta
{
  "id": "cute.tensor.array_engine",
  "learned": false,
  "title": "ArrayEngine · 查看张量的自有元素存储",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ArrayEngine": "以固定容量保存元素, 用 begin 取得传给张量的迭代器."
  },
  "knowledge_points": [
    "容器内 4 个 int 与张量视图共享存储. 写入 (1,1) 后底层偏移 3 发生变化."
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
    ArrayEngine<int, 4> storage{};
    auto view = make_tensor(storage.begin(), make_shape(_2{}, _2{}));
    view(1, 1) = 9;
    assert(storage.begin()[3] == 9);
}
