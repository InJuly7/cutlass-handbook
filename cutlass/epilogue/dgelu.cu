/* demo-meta
{
  "id": "cutlass.epilogue.dgelu",
  "learned": false,
  "title": "dGELU · 由前向输入计算 GELU 梯度",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "dGELU": "将上游梯度乘以 tanh 近似 GELU 对原输入的导数。"
  },
  "knowledge_points": [
    "对正负输入用中心差分独立核对梯度，输入为零时导数等于 0.5。核对四元素片段与标量结果一致。"
  ],
  "prerequisites": [
    "cutlass.epilogue.gelu_taylor",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cutlass/epilogue/thread/activation.h>

int main() {
    using cutlass::epilogue::thread::dGELU;
    const dGELU<float> backward{};
    const auto forward = [](double x) {
        return 0.5 * x * (1 + std::tanh(0.7978845608028654 * (x + 0.044715 * x*x*x)));
    };
    cutlass::Array<float, 4> delta{{2.f, -3.f, 4.f, -1.f}};
    cutlass::Array<float, 4> input{{-2.f, -0.5f, 0.f, 2.f}};
    const auto result = dGELU<cutlass::Array<float, 4>>{}(delta, input);
    for (int i = 0; i < 4; ++i) {
        const double x = input[i];
        const double expected = delta[i] * (forward(x + 1e-4) - forward(x - 1e-4)) / 2e-4;
        assert(std::abs(result[i] - expected) < 2e-5);
        assert(result[i] == backward(delta[i], input[i]));
    }
    assert(backward(4.f, 0.f) == 2.f);
}
