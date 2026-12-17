/* demo-meta
{
  "id": "cutlass.numeric.fast_exp",
  "learned": false,
  "title": "cutlass::fast_exp · 计算浮点指数",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "primitives": {
    "cutlass::fast_exp": "使用 CUTLASS 提供的浮点指数接口计算 e 的输入次方。"
  },
  "lesson": "primitive",
  "knowledge_points": [
    "以正值、零和负值核对浮点结果，并检查同一轮 softmax 的减最大值之后仍得到相同的概率。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cmath>
#include <initializer_list>
#include <cutlass/fast_math.h>

int main() {
    for (float x : {-8.0f, -2.0f, 0.0f, 1.0f}) {
        const float reference = std::exp(x);
        assert(std::abs(cutlass::fast_exp(x) - reference) <= 1.e-6f * reference);
    }

    const float high = 4.0f;
    const float low = 1.0f;
    const float shifted = cutlass::fast_exp(low - high);
    const float probability = shifted / (1.0f + shifted);
    const float direct = std::exp(low) / (std::exp(low) + std::exp(high));
    assert(std::abs(probability - direct) <= 1.e-6f * direct);
}
