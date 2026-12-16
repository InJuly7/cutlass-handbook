/* demo-meta
{
  "id": "cute.attention.convert",
  "learned": false,
  "title": "把连续片段从 FP32 转成 FP16",
  "standard": "c++17",
  "section": "cute/attention",
  "kind": "cuda",
  "tags": [
    "flash-attention",
    "convert"
  ],
  "knowledge_points": [
    "NumericArrayConverter 成批转换 cutlass::Array",
    "make_rmem_ptr 给转换后的数组加寄存器标签, 视图不能超过数组寿命"
  ],
  "prerequisites": [
    "cute.attention.rows"
  ],
  "references": [
    "https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/utils.h#L228-L236"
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
