/* demo-meta
{
  "id": "cutlass.reference.uncompress",
  "learned": false,
  "title": "cutlass::uncompress · 还原 2:4 稀疏矩阵",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::uncompress": "用元数据记录的保留位置把压缩行还原为稠密行, 被舍弃的坐标填零."
  },
  "knowledge_points": [
    "用一字元数据还原 32 个 INT8 元素. 前七组与最后一组使用不同的保留位置."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_ref",
    "cutlass.layout.row_major",
    "cutlass.reference.tensor_fill_random_sparse_meta"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cstdint>
#include <cutlass/numeric_conversion.h>
#include <cutlass/util/host_uncompress.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    int8_t compressed[16], dense[32];
    for (int i = 0; i < 16; ++i) compressed[i] = int8_t(i + 1);
    for (auto& x : dense) x = -1;
    uint32_t metadata[]{0xd8888888u};
    cutlass::TensorRef<int8_t, Row> src(compressed, Row(16)), dst(dense, Row(32));
    cutlass::TensorRef<uint32_t, Row> meta(metadata, Row(1));
    cutlass::uncompress(dst, src, meta, 1, 32);

    for (int group = 0; group < 8; ++group) {
        int first = group == 7 ? 1 : 0;
        int second = group == 7 ? 3 : 2;
        for (int lane = 0; lane < 4; ++lane) {
            int expected = lane == first ? 2 * group + 1 :
                           lane == second ? 2 * group + 2 : 0;
            assert(dense[4 * group + lane] == expected);
        }
    }
}
