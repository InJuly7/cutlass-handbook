/* demo-meta
{
  "id": "cute.tensor.is_rmem",
  "learned": false,
  "title": "is_rmem · 核对寄存器张量的地址空间标签",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_rmem": "通过指针或张量引擎的类型检查寄存器视图. 显式 GMEM 和 SMEM 标记会给出 false."
  },
  "knowledge_points": [
    "用同一整数构造三种带标签的视图, 在编译期核对判断结果."
  ],
  "prerequisites": [
    "cute.tensor.make_gmem_ptr",
    "cute.tensor.make_smem_ptr",
    "cute.tensor.make_rmem_ptr",
    "cute.tensor.make_tensor",
    "cute.layout.make_layout"
  ]
}
*/
#include <cute/tensor.hpp>

int main() {
    int sample = 3;
    auto global = cute::make_tensor(cute::make_gmem_ptr(&sample), cute::make_layout(cute::_1{}));
    auto shared = cute::make_tensor(cute::make_smem_ptr(&sample), cute::make_layout(cute::_1{}));
    auto reg = cute::make_tensor(cute::make_rmem_ptr(&sample), cute::make_layout(cute::_1{}));
    static_assert(!cute::is_rmem<decltype(global)>::value);
    static_assert(!cute::is_rmem<decltype(shared)>::value);
    static_assert(cute::is_rmem<decltype(reg)>::value);
}
