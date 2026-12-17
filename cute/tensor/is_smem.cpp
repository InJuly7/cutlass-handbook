/* demo-meta
{
  "id": "cute.tensor.is_smem",
  "learned": false,
  "title": "is_smem · 判断视图是否带共享内存标签",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_smem": "从 CuTe 指针或张量类型递归检查共享内存标签."
  },
  "knowledge_points": [
    "同一底层存储包装成不同标签, 由静态断言检查类型判断."
  ],
  "prerequisites": [
    "cute.tensor.is_rmem"
  ]
}
*/
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    int item = 1;
    auto global_ptr = make_gmem_ptr(&item);
    auto shared_ptr = make_smem_ptr(&item);
    auto target = make_tensor(shared_ptr, make_layout(_1{}));
    static_assert(is_smem<decltype(shared_ptr)>::value);
    static_assert(is_smem<decltype(target)>::value);
    static_assert(!is_smem<decltype(global_ptr)>::value);
    static_assert(!is_smem<decltype(&item)>::value);
}
