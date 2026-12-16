/* demo-meta
{
  "id": "cutlass.numeric.numeric_array_converter",
  "learned": false,
  "title": "Array / NumericArrayConverter / make_rmem_ptr · 批量转换元素类型",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "primitives": {
    "Array": "固定长度的同类型元素容器",
    "NumericArrayConverter": "将固定数量的源元素转换为指定目标类型",
    "make_rmem_ptr": "为已有指针附加寄存器空间标记"
  },
  "knowledge_points": [
    "NumericArrayConverter 成批转换 cutlass::Array",
    "make_rmem_ptr 给转换后的数组加寄存器标签, 视图不能超过数组寿命"
  ],
  "prerequisites": [
    "cute.tensor.make_gmem_ptr"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/numeric_conversion.h>

using namespace cute;

int main() {
    using H = cutlass::half_t;
    cutlass::Array<float, 4> scores;
    for (int i = 0; i < 4; ++i) scores[i] = 0.25f * i;
    cutlass::NumericArrayConverter<H, float, 4> convert;
    auto halves = convert(scores);
    auto view = make_tensor(make_rmem_ptr(halves.data()), make_shape(_2{}, _2{}));
    for (int i = 0; i < 4; ++i)
        assert(float(view(i % 2, i / 2)) == scores[i]);
}
