/* demo-meta
{
  "id": "cutlass.conv.operator",
  "learned": false,
  "title": "cutlass::conv::Operator · 标识前向和两类反向问题",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::conv::Operator": "选定卷积的输出目标, 对应前向输出、输入梯度或权重梯度."
  },
  "knowledge_points": [
    "三个计算方向使用不同的标签."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/conv/convolution.h>

using namespace cute;

int main() {
    using Op = cutlass::conv::Operator;
    static_assert(Op::kFprop != Op::kDgrad && Op::kDgrad != Op::kWgrad);
}
