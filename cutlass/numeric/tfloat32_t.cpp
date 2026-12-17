/* demo-meta
{
  "id": "cutlass.numeric.tfloat32_t",
  "learned": false,
  "title": "cutlass::tfloat32_t · 存放舍入到 TF32 精度的数值",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::tfloat32_t": "使用 32 位存储和 FP32 指数范围表达 10 位尾数的 TensorFloat-32."
  },
  "knowledge_points": [
    "用两个靠近 1 的 FP32 值验证舍入到 1.0 和相邻的 TF32 值."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/tfloat32.h>

int main() {
    cutlass::tfloat32_t near_one(1.0001f);
    cutlass::tfloat32_t next(1.0009f);
    static_assert(sizeof(near_one) == sizeof(float));
    assert(float(near_one) == 1.f);
    assert(float(next) == 1.0009765625f);
}
