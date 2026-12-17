/* demo-meta
{
  "id": "cutlass.numeric.negative_zero",
  "learned": false,
  "title": "cutlass::constants::negative_zero · 构造保留符号位的零",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::constants::negative_zero": "为所选 CUTLASS 元素类型构造负零，可用作区分正负零的标记值。"
  },
  "knowledge_points": [
    "FP32 与 FP16 的负零均与 0 数值相等；转成 FP32 后符号检查均为负。"
  ],
  "prerequisites": [
    "cutlass.numeric.half_t"
  ]
}
*/
#include <cutlass/constants.h>
#include <cassert>
#include <cmath>

int main() {
    auto fp32 = cutlass::constants::negative_zero<float>();
    auto fp16 = cutlass::constants::negative_zero<cutlass::half_t>();
    assert(fp32 == 0.0f && std::signbit(fp32));
    assert(float(fp16) == 0.0f && std::signbit(float(fp16)));
}
