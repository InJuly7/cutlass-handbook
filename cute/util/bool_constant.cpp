/* demo-meta
{
  "id": "cute.util.bool_constant",
  "learned": false,
  "title": "bool_constant - 把布尔值保留在类型中",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "bool_constant": "把布尔值保留在类型中"
  },
  "knowledge_points": [
    "以 true 和 false 实例化两个类型, 让同一个泛型 lambda 在编译期选择不同返回值."
  ],
  "prerequisites": []
}
*/
#include <cute/numeric/integral_constant.hpp>

int main() {
    constexpr auto choose_value = [](auto tag) {
        if constexpr (decltype(tag)::value) return 7;
        else return 11;
    };
    static_assert(choose_value(cute::bool_constant<true>{}) == 7);
    static_assert(choose_value(cute::bool_constant<false>{}) == 11);
}
