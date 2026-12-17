/* demo-meta
{
  "id": "cutlass.numeric.fast_max",
  "learned": false,
  "title": "cutlass::fast_max · 取较大值",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::fast_max": "通用模板比较两个同类型元素. float 特化调用 fmaxf."
  },
  "knowledge_points": [
    "验证整数和浮点上界. float 的一个输入为 NaN 时返回另一个数."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <limits>
#include <cutlass/fast_math.h>

int main() {
    assert(cutlass::fast_max(-7, -4) == -4);
    assert(cutlass::fast_max(2.5f, -1.0f) == 2.5f);
    float nan = std::numeric_limits<float>::quiet_NaN();
    assert(cutlass::fast_max(nan, 3.0f) == 3.0f);
    assert(cutlass::fast_max(3.0f, nan) == 3.0f);
}
