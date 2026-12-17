/* demo-meta
{
  "id": "cutlass.reference.uncompress_ell_block_sparse",
  "learned": false,
  "title": "cutlass::uncompress_ell_block_sparse · 将 ELL 块散布到稠密矩阵",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::uncompress_ell_block_sparse": "依据 ELL 表把有效块复制到相应的稠密块列，忽略 -1 空槽，保留未写入的目标位置。"
  },
  "knowledge_points": [
    "大小为 2×2 的有效块写入末列块，源缓冲区的空槽内容不进入结果。"
  ],
  "prerequisites": [
    "cutlass.reference.tensor_fill_random_ell_idx",
    "cutlass.layout.tensor_ref",
    "cutlass.layout.row_major"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/numeric_conversion.h>
#include <cutlass/util/host_uncompress.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    int stored[]{1, 2, 9, 9, 3, 4, 9, 9};
    int block_indices[]{2, -1};
    int dense[12];
    for (auto& value : dense)
        value = -7;
    cutlass::TensorRef<int, Row> dst(dense, Row(6));
    cutlass::TensorRef<int, Row> src(stored, Row(4)), idx(block_indices, Row(2));
    cutlass::uncompress_ell_block_sparse(dst, src, idx, 2, 6, 4, 2);

    int expected[]{-7, -7, -7, -7, 1, 2, -7, -7, -7, -7, 3, 4};
    for (int i = 0; i < 12; ++i)
        assert(dense[i] == expected[i]);
}
