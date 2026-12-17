/* demo-meta
{
  "id": "cutlass.reference.tensor_fill_random_gaussian",
  "learned": false,
  "title": "TensorFillRandomGaussian · 在主机视图中填充高斯数据",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "TensorFillRandomGaussian": "以指定种子、均值和标准差填充视图的逻辑元素。"
  },
  "knowledge_points": [
    "用标准差 0 验证逻辑元素取得均值且行尾填充保留，再以非零标准差检查同种子可复现。"
  ],
  "prerequisites": [
    "cutlass.reference.tensor_fill_random_uniform"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/util/reference/host/tensor_fill.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    float first[8]{};
    float second[8]{};
    const cutlass::TensorView<float, Row> a(first, Row(4), {2, 3});
    const cutlass::TensorView<float, Row> b(second, Row(4), {2, 3});
    cutlass::reference::host::TensorFillRandomGaussian(a, 2026, 2.0, 0.0);
    for (int i : {0, 1, 2, 4, 5, 6}) {
        assert(first[i] == 2.0f);
    }

    cutlass::reference::host::TensorFillRandomGaussian(a, 2026, 2.0, 0.5);
    cutlass::reference::host::TensorFillRandomGaussian(b, 2026, 2.0, 0.5);
    for (int i = 0; i < 8; ++i) {
        assert(first[i] == second[i]);
    }
    assert(first[3] == 0.0f && first[7] == 0.0f);
}
