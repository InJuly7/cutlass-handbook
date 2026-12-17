/* demo-meta
{
  "id": "cutlass.library.numeric_type_id",
  "learned": false,
  "title": "cutlass::library::NumericTypeID · 用运行期值描述元素类型",
  "standard": "c++17",
  "section": "cutlass/library",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::library::NumericTypeID": "以枚举值标记 Library 操作中各输入、输出和累加元素的类型."
  },
  "knowledge_points": [
    "让 A 与 B 共享 FP16 描述, 并核对 FP32 累加类型拥有独立枚举值."
  ],
  "prerequisites": []
}
*/
#include <array>
#include <cassert>
#include <cutlass/library/types.h>

int main() {
    using Type = cutlass::library::NumericTypeID;
    constexpr std::array<Type, 3> requested{Type::kF16, Type::kF16, Type::kF32};
    static_assert(requested[0] == requested[1]);
    static_assert(requested[0] != requested[2]);
    Type accumulator = requested[2];
    assert(accumulator == Type::kF32);
}
