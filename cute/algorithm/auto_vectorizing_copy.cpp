/* demo-meta
{
  "id": "cute.algorithm.auto_vectorizing_copy",
  "learned": false,
  "title": "AutoVectorizingCopy · 选择默认的高对齐复制策略",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "AutoVectorizingCopy": "使用 128 位对齐假设，让复制算法按源和目标布局选择向量宽度。"
  },
  "knowledge_points": [
    "对齐源与目标的起始地址，实际复制 8 个整数并验证结果。"
  ],
  "prerequisites": [
    "cute.algorithm.auto_vector"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

int main() {
    alignas(16) const int source[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    alignas(16) int target[8] = {};
    auto src = cute::make_tensor(source + 0, cute::make_shape(cute::_8{}));
    auto dst = cute::make_tensor(target + 0, cute::make_shape(cute::_8{}));
    cute::copy(cute::AutoVectorizingCopy{}, src, dst);
    for (int i = 0; i < 8; ++i) {
        assert(target[i] == source[i]);
    }
}
