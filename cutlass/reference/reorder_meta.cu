/* demo-meta
{
  "id": "cutlass.reference.reorder_meta",
  "learned": false,
  "title": "cutlass::reorder_meta · 为稀疏 MMA 重排元数据",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reorder_meta": "在主机端重排稀疏元数据行，并根据行列奇偶交换 2×2 子块中的位置."
  },
  "knowledge_points": [
    "用互不相同的 16 位值核对几个已知映射，再验证整个 32×2 元数据块无重复和遗漏."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_ref",
    "cutlass.layout.gemm_coord",
    "cutlass.layout.row_major"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cstdint>
#include <cutlass/numeric_conversion.h>
#include <cutlass/util/host_reorder.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    uint16_t input[64], output[64]{};
    for (int i = 0; i < 64; ++i) input[i] = uint16_t(i + 1);
    cutlass::TensorRef<uint16_t, Row> src(input, Row(2));
    cutlass::TensorRef<uint16_t, Row> dst(output, Row(2));
    cutlass::reorder_meta(dst, src, {32, 1, 2});

    assert(dst.at({4, 0}) == src.at({1, 0}));
    assert(dst.at({0, 1}) == src.at({8, 0}));
    assert(dst.at({1, 0}) == src.at({0, 1}));
    bool seen[65]{};
    for (auto value : output) {
        assert(value > 0 && value <= 64);
        assert(!seen[value]);
        seen[value] = true;
    }
}
