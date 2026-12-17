/* demo-meta
{
  "id": "cutlass.conv.conv_size_a",
  "learned": false,
  "title": "size_A · 读取正向卷积输入激活 NHWC的存储跨度",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "size_A": "读取正向卷积输入激活 NHWC的存储跨度"
  },
  "knowledge_points": [
    "使用紧凑布局构造问题，核对该卷积操作数的存储跨度等于各轴长度乘积。分配单位为元素。"
  ],
  "prerequisites": [
    "cutlass.conv.conv_problem_shape",
    "cutlass.conv.mode",
    "cutlass.conv.operator"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/conv/convnd_problem_shape.hpp>

int main() {
    using Op = cutlass::conv::ConvProblemShape<cutlass::conv::Operator::kFprop,2>;
    Op p(cutlass::conv::Mode::kCrossCorrelation,
         {2,7,9,8}, {16,3,3,8}, {1,1}, {1,1}, {2,2}, {1,1}, 1);
    assert(p.size_A() == 2*7*9*8);
}
