/* demo-meta
{
  "id": "cutlass.epilogue.fast_log",
  "learned": false,
  "title": "fast_log · 对正数求自然对数",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "fast_log": "使用快速自然对数实现. 浮点结果按容差检查."
  },
  "knowledge_points": [
    "log(1) 接近 0, log(2) 接近 0.693147."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/fast_math.h>

using namespace cute;

int main() {
    assert(fabsf(cutlass::fast_log(1.f)) < 1e-6f);
    assert(fabsf(cutlass::fast_log(2.f) - 0.693147f) < 1e-5f);
}
