/* demo-meta
{
  "id": "cutlass.epilogue.drelu",
  "learned": false,
  "title": "dReLU · 按前向掩码选择上游梯度",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "dReLU": "前向 ReLU 通过的位置保留梯度，其余置零。"
  },
  "knowledge_points": [
    "核对标量和四元素片段的布尔掩码，保留负的上游梯度，并清零未通过的梯度。"
  ],
  "prerequisites": [
    "cutlass.epilogue.relu",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/epilogue/thread/activation.h>

int main() {
    using cutlass::epilogue::thread::dReLU;
    const dReLU<float> backward{};
    assert(backward(-3.f, true) == -3.f);
    assert(backward(5.f, false) == 0.f);
    const cutlass::Array<float, 4> delta{{-3.f, 5.f, 1.f, -7.f}};
    bool mask[]{true, false, false, true};
    const auto result = dReLU<cutlass::Array<float, 4>>{}(delta, mask);
    for (int i = 0; i < 4; ++i)
        assert(result[i] == (mask[i] ? delta[i] : 0.f));
}
