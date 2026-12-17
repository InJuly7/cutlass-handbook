/* demo-meta
{
  "id": "cutlass.reference.relatively_equal",
  "learned": false,
  "title": "relatively_equal · 比较数值时同时考虑尺度和近零区间",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "relatively_equal": "浮点输入按绝对值之和计算相对容差. 近零区间使用给定的误差尺度下限."
  },
  "knowledge_points": [
    "检查常规尺度能容忍小偏差, 近零时阈值受下限控制."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/relatively_equal.h>

int main() {
    assert(cutlass::relatively_equal(1000.0f, 1001.0f, 0.001f, 1.0f));
    assert(!cutlass::relatively_equal(1.0f, 1.1f, 0.001f, 1.0f));
    assert(cutlass::relatively_equal(0.0f, 0.0005f, 0.001f, 1.0f));
    assert(!cutlass::relatively_equal(0.0f, 0.002f, 0.001f, 1.0f));
}
