/* demo-meta
{
  "id": "cute.util.forward",
  "learned": false,
  "title": "cute::forward · 保留转发参数的值类别",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::forward": "在 host 和 device 的模板调用中按推导出的类型转发实参。"
  },
  "knowledge_points": [
    "同一个转发函数将左值送到左值重载，将临时值送到右值重载。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/util/type_traits.hpp>

constexpr bool is_rvalue(int&) { return false; }
constexpr bool is_rvalue(int&&) { return true; }

template <class T>
constexpr bool inspect(T&& value) {
    return is_rvalue(cute::forward<T>(value));
}

int main() {
    int value = 7;
    assert(!inspect(value));
    static_assert(inspect(7));
}
