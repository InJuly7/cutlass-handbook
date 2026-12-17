/* demo-meta
{
  "id": "cutlass.epilogue.gelu_taylor",
  "learned": false,
  "title": "GELU_taylor · 用双曲正切近似计算 GELU 激活",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GELU_taylor": "使用带三次项的 tanh 公式近似标准 GELU。"
  },
  "knowledge_points": [
    "用独立公式核对五个标量，输入含绝对值为 3 的正负数，以校验三次项。"
  ],
  "prerequisites": [
    "cutlass.epilogue.gelu"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <initializer_list>
#include <cutlass/epilogue/thread/activation.h>

int main() {
    const cutlass::epilogue::thread::GELU_taylor<float> activate{};
    for (float x : {-3.0f, -1.0f, 0.0f, 1.0f, 3.0f}) {
        const float expected = 0.5f * x * (1.0f + std::tanh(0.79788456f * (x + 0.044715f * x * x * x)));
        assert(std::abs(activate(x) - expected) < 1.0e-6f);
    }
}
