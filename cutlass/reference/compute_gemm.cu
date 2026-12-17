/* demo-meta
{
  "id": "cutlass.reference.compute_gemm",
  "learned": false,
  "title": "cutlass::reference::host::compute_gemm · 以独立 C 和 D 计算主机参考矩阵乘",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reference::host::compute_gemm": "在主机按矩阵布局执行点积，可指定初始累加值，并将 alpha 乘积与 beta 残差写入独立输出。示例使用 NVCC 编译固定版本的头文件。"
  },
  "knowledge_points": [
    "2×2 矩阵用非零初始累加值，核对四个结果，并检查残差矩阵保持原值。"
  ],
  "prerequisites": [
    "cutlass.layout.row_major",
    "cutlass.layout.tensor_ref",
    "cutlass.layout.gemm_coord"
  ]
}
*/
#include <cassert>
#include <cutlass/util/reference/host/gemm.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    float a[]{1, 2, 3, 4}, b[]{2, 0, 1, 3};
    float c[]{1, 2, 3, 4}, d[4]{};
    cutlass::TensorRef<float, Row> input_a(a, Row(2)), input_b(b, Row(2));
    cutlass::TensorRef<float, Row> residual(c, Row(2)), output(d, Row(2));
    cutlass::reference::host::compute_gemm({2, 2, 2}, 2.f, input_a, input_b, 3.f, residual, output, 1.f);
    float expected[]{13, 20, 31, 38};
    for (int i = 0; i < 4; ++i) {
        assert(d[i] == expected[i]);
        assert(c[i] == float(i + 1));
    }
}
