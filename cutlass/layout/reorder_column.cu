/* demo-meta
{
  "id": "cutlass.layout.reorder_column",
  "learned": false,
  "title": "cutlass::reorder_column · 重排交错 GEMM 的 B 矩阵列",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reorder_column": "用交错宽度分组重排列坐标, 保留每个元素原来的归约行."
  },
  "knowledge_points": [
    "核对交错宽度 16 的整组固定置换, 并证明两行独立采用同一置换."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_ref",
    "cutlass.layout.gemm_coord",
    "cutlass.layout.row_major"
  ]
}
*/
#include <cassert>
#include <cutlass/numeric_conversion.h>
#include <cutlass/util/host_reorder.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    int original[32];
    int reordered[32]{};
    for (int i = 0; i < 32; ++i) original[i] = i;
    cutlass::TensorRef<int, Row> src(original, Row(16));
    cutlass::TensorRef<int, Row> dst(reordered, Row(16));
    cutlass::reorder_column<16>(dst, src, {1, 16, 2});

    constexpr int input_col[]{0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15};
    for (int k = 0; k < 2; ++k)
        for (int n = 0; n < 16; ++n)
            assert(dst.at({k, n}) == src.at({k, input_col[n]}));
}
