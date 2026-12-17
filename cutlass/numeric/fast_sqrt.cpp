/* demo-meta
{
  "id": "cutlass.numeric.fast_sqrt",
  "learned": false,
  "title": "cutlass::fast_sqrt · 取非负数的平方根",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::fast_sqrt": "以相同接口在主机和设备计算浮点平方根. float 和 double 保留各自的返回类型."
  },
  "knowledge_points": [
    "核对 float、double 两种重载的返回类型及零和完全平方数的结果."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/fast_math.h>

int main() {
    static_assert(std::is_same_v<decltype(cutlass::fast_sqrt(4.f)), float>);
    static_assert(std::is_same_v<decltype(cutlass::fast_sqrt(4.0)), double>);
    assert(cutlass::fast_sqrt(0.f) == 0.f);
    assert(cutlass::fast_sqrt(49.f) == 7.f);
    assert(cutlass::fast_sqrt(81.0) == 9.0);
}
