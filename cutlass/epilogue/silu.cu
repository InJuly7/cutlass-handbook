/* demo-meta
{
  "id": "cutlass.epilogue.silu",
  "learned": false,
  "title": "SiLu · 对输入乘上其 sigmoid",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SiLu": "以 x×sigmoid(x) 计算平滑激活."
  },
  "knowledge_points": [
    "输入 0 得到 0, 输入 1 的结果等于 sigmoid(1)."
  ],
  "prerequisites": [
    "cutlass.epilogue.sigmoid"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/activation.h>

using namespace cute;

int main() {
    cutlass::epilogue::thread::SiLu<float> op;
    cutlass::epilogue::thread::Sigmoid<float> sigmoid;
    assert(op(0.f) == 0.f);
    assert(fabsf(op(1.f) - sigmoid(1.f)) < 1e-6f);
    assert(op(-1.f) < 0.f);
}
