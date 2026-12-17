/* demo-meta
{
  "id": "cute.tensor.make_gmem_ptr",
  "learned": false,
  "title": "make_gmem_ptr · 全局内存指针标签",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_gmem_ptr": "标记全局内存指针"
  },
  "knowledge_points": [
    "包装指针不会分配或搬运数据. 此处只检查包装类型, 不解引用."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

int main() {
    int* ptr = nullptr;
    auto wrapped = make_gmem_ptr(ptr);
    static_assert(!std::is_same_v<decltype(wrapped), int*>);
    static_assert(sizeof(wrapped) == sizeof(ptr));
}
