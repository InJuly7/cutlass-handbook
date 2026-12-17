/* demo-meta
{
  "id": "cutlass.numeric.cutlass_numeric_limits",
  "learned": false,
  "title": "cutlass::platform::numeric_limits · 读取 CUTLASS 浮点类型的数值界限",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::platform::numeric_limits": "读取 CUTLASS 浮点类型的数值界限"
  },
  "knowledge_points": [
    "读取 BF16 的最大有限值和正无穷。用 float 表示这两个值并检查它们的分类。"
  ],
  "prerequisites": [
    "cutlass.numeric.bf16",
    "cute.layout.max"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/bfloat16.h>

int main() {
    using Limits = cutlass::platform::numeric_limits<cutlass::bfloat16_t>;
    const float upper=static_cast<float>(Limits::max());
    const float inf=static_cast<float>(Limits::infinity());
    assert(std::isfinite(upper) && upper>0.f && std::isinf(inf));
}
