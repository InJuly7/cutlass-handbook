/* demo-meta
{
  "id": "cute.algorithm.copy_aligned",
  "learned": false,
  "title": "copy_aligned · 在对齐前提下复制连续张量",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "copy_aligned": "在对齐前提下复制连续张量"
  },
  "knowledge_points": [
    "用 16 字节对齐的源和目的覆盖四个 int, 校验复制完成后所有目的元素等于输入."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

int main() {
    alignas(16) int input[4] = {4, -2, 9, 11};
    alignas(16) int output[4] = {};
    auto src = cute::make_tensor(input + 0, cute::_4{});
    auto dst = cute::make_tensor(output + 0, cute::_4{});
    cute::copy_aligned(src, dst);
    for (int i = 0; i < 4; ++i) assert(output[i] == input[i]);
}
