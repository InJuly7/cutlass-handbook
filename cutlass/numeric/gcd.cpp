/* demo-meta
{
  "id": "cutlass.numeric.gcd",
  "learned": false,
  "title": "cutlass::gcd · 计算两个分块尺寸的最大公约数",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::gcd": "计算两个分块尺寸的最大公约数"
  },
  "knowledge_points": [
    "64 和 48 的公约数是 16，互质尺寸返回 1。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cstdint>
#include <cutlass/fast_math.h>
int main() {
    assert(cutlass::gcd(64, 48) == 16);
    assert(cutlass::gcd(7, 16) == 1);
}
