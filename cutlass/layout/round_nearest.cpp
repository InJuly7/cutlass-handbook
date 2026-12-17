/* demo-meta
{
  "id": "cutlass.layout.round_nearest",
  "learned": false,
  "title": "round_nearest · 向上补齐到指定倍数",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "round_nearest": "给定非负值和正的对齐单位, 返回不小于输入的最小倍数."
  },
  "knowledge_points": [
    "以 16 为单位核对零、整倍数和刚超出边界的输入."
  ],
  "prerequisites": []
}
*/
#include <cutlass/fast_math.h>

int main() {
    static_assert(cutlass::round_nearest(0, 16) == 0);
    static_assert(cutlass::round_nearest(16, 16) == 16);
    static_assert(cutlass::round_nearest(17, 16) == 32);
}
