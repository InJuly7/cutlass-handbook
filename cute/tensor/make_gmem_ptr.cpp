/* demo-meta
{
  "id": "cute.tensor.make_gmem_ptr",
  "learned": false,
  "title": "make_gmem_ptr / make_smem_ptr / make_rmem_ptr · 给指针标记地址空间",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "primitives": {
    "make_gmem_ptr": "标记全局内存指针",
    "make_smem_ptr": "标记共享内存指针",
    "make_rmem_ptr": "标记寄存器空间指针"
  },
  "knowledge_points": [
    "三个函数都不分配或搬运数据. 这里只用空指针检查类型标签, 不解引用."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    int* ptr = nullptr;
    auto g = make_gmem_ptr(ptr);
    auto s = make_smem_ptr(ptr);
    auto r = make_rmem_ptr(ptr);
    static_assert(is_gmem_v<decltype(g)>);
    static_assert(is_smem_v<decltype(s)>);
    static_assert(is_rmem_v<decltype(r)>);
    static_assert(!is_smem_v<decltype(g)>);
}
