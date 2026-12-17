/* demo-meta
{
  "id": "cutlass.epilogue.relu",
  "learned": false,
  "title": "ReLu · 应用可配置的下界",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ReLu": "把输入压到指定的最小值. 使用默认阈值时为 max(x,0)."
  },
  "knowledge_points": [
    "负输入被截为 0, 正输入保持. 传入阈值 2 时, 1 被截为 2."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/activation.h>

using namespace cute;

int main() {
    cutlass::epilogue::thread::ReLu<float> op;
    assert(op(-2.f) == 0.f && op(3.f) == 3.f);
    assert(op(2.f, 1.f) == 2.f);
}
