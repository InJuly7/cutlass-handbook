/* demo-meta
{
  "id": "cutlass.numeric.bits_to_bytes",
  "learned": false,
  "title": "cutlass::bits_to_bytes · 将位数向上取整为字节数",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::bits_to_bytes": "按 8 位为一个字节换算所需存储, 不足整字节时向上取整."
  },
  "knowledge_points": [
    "比较 0、8 和 9 位的结果, 再核对 17 个四位元素需要 9 字节."
  ],
  "prerequisites": []
}
*/
#include <cstdint>
#include <cutlass/numeric_size.h>

int main() {
    static_assert(cutlass::bits_to_bytes(0) == 0);
    static_assert(cutlass::bits_to_bytes(8) == 1);
    static_assert(cutlass::bits_to_bytes(9) == 2);
    static_assert(cutlass::bits_to_bytes<int64_t>(17 * 4) == 9);
}
