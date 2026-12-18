/* demo-meta
{
  "id": "cutlass.epilogue.tanh",
  "learned": false,
  "title": "Tanh · 计算双曲正切激活",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tanh": "对标量或片段逐元素施加 tanh。"
  },
  "knowledge_points": [
    "核对正、负、零和较大输入的数值，以及四元素片段的逐元素结果。"
  ],
  "prerequisites": [
    "cutlass.numeric.fast_tanh",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cutlass/epilogue/thread/activation.h>

int main() {
    using cutlass::epilogue::thread::Tanh;
    const cutlass::Array<float, 4> input{{-3.f, -0.5f, 0.f, 4.f}};
    auto values = Tanh<cutlass::Array<float, 4>>{}(input);
    for (int i = 0; i < 4; ++i) {
        assert(std::abs(values[i] - std::tanh(input[i])) < 1e-6f);
        assert(values[i] == Tanh<float>{}(input[i]));
    }
}
