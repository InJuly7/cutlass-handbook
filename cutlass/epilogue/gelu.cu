/* demo-meta
{
  "id": "cutlass.epilogue.gelu",
  "learned": false,
  "title": "GELU · 用误差函数计算 GELU 激活",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GELU": "用误差函数计算标准 GELU，按 x·Φ(x) 得到输出。"
  },
  "knowledge_points": [
    "对负值、零和正值计算标量，核对误差函数参考值。"
  ],
  "prerequisites": [],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <initializer_list>
#include <cutlass/epilogue/thread/activation.h>

int main() {
    const cutlass::epilogue::thread::GELU<float> activate{};
    for (float x : {-3.0f, -1.0f, 0.0f, 1.0f, 3.0f}) {
        const float expected = 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f)));
        assert(std::abs(activate(x) - expected) < 1.0e-6f);
    }
}
