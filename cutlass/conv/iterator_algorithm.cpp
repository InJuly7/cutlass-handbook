/* demo-meta
{
  "id": "cutlass.conv.iterator_algorithm",
  "learned": false,
  "title": "IteratorAlgorithm · 选择卷积迭代器策略",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "IteratorAlgorithm": "解析策略逐项按坐标计算位置, 优化策略使用预计算状态且有适用条件."
  },
  "knowledge_points": [
    "解析、优化以及固定步长和膨胀率对应各自的迭代器策略."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/conv/convolution.h>

using namespace cute;

int main() {
    using Algo = cutlass::conv::IteratorAlgorithm;
    static_assert(Algo::kAnalytic != Algo::kOptimized);
    static_assert(Algo::kFixedStrideDilation != Algo::kOptimized);
}
