/* demo-meta
{
  "id": "cutlass.epilogue.sigmoid",
  "learned": false,
  "title": "Sigmoid · 把输入映射为概率值",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sigmoid": "对每个值执行 logistic 函数 1 / (1 + exp(-x))."
  },
  "knowledge_points": [
    "输入 0 时结果为 0.5, 正负输入的结果分居两侧."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/activation.h>

using namespace cute;

int main() {
    cutlass::epilogue::thread::Sigmoid<float> op;
    assert(op(0.f) == 0.5f);
    assert(op(-1.f) < 0.5f && op(1.f) > 0.5f);
}
