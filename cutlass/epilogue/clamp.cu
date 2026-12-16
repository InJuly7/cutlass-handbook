/* demo-meta
{
  "id": "cutlass.epilogue.clamp",
  "learned": false,
  "title": "Clamp · 限制元素取值范围",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Clamp": "将低于下界的值替换为下界, 高于上界的值替换为上界."
  },
  "knowledge_points": [
    "区间内的值保持原样. 此处使用可精确表示的二进制分数."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/activation.h>

using namespace cute;

int main() {
    cutlass::epilogue::thread::Clamp<float> op;
    assert(op(-1.f, 0.25f, 0.75f) == 0.25f);
    assert(op(0.5f, 0.25f, 0.75f) == 0.5f);
    assert(op(2.f, 0.25f, 0.75f) == 0.75f);
}
