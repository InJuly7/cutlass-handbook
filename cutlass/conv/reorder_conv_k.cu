/* demo-meta
{
  "id": "cutlass.conv.reorder_conv_k",
  "learned": false,
  "title": "cutlass::reorder_convK · 重排交错滤波器的输出通道",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reorder_convK": "把卷积滤波器引用映射为交错矩阵, 对映射后的输出通道执行列重排."
  },
  "knowledge_points": [
    "1×1 滤波器使用交错宽度 16, 对每个输入通道核对同一组输出通道置换."
  ],
  "prerequisites": [
    "cutlass.conv.tensor_cxrskx",
    "cutlass.layout.reorder_column"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/tensor.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/util/host_reorder.h>

int main() {
    using Filters = cutlass::layout::TensorCxRSKx<16>;
    auto layout = Filters::packed({16, 1, 1, 16});
    int original[256];
    int reordered[256]{};
    for (int i = 0; i < 256; ++i) original[i] = i;
    cutlass::TensorRef<int, Filters> src(original, layout);
    cutlass::TensorRef<int, Filters> dst(reordered, layout);
    cutlass::reorder_convK<16, 16>(dst, src, {1, 16, 16});

    constexpr int input_filter[]{0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15};
    for (int c = 0; c < 16; ++c)
        for (int k = 0; k < 16; ++k)
            assert(dst.at({k, 0, 0, c}) == src.at({input_filter[k], 0, 0, c}));
}
