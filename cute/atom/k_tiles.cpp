/* demo-meta
{
  "id": "cute.atom.k_tiles",
  "learned": false,
  "title": "沿 K 保留归约循环",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "tags": [
    "cute-gemm",
    "k_tiles",
    "lei"
  ],
  "knowledge_points": [
    "local_tile 固定 M 块并用 _ 保留 K 块",
    "区分块内 k 和块编号, 检查两块交界"
  ],
  "prerequisites": [
    "cute.layout.transpose"
  ],
  "references": [
    "https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-simple.cu#L15-L32",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L89-L91"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto ids = make_identity_tensor(make_shape(_4{}, _8{}));
    auto a = local_tile(ids, make_tile(_2{}, _4{}), make_coord(1, _));
    static_assert(size<2>(a) == 2);
    // 选中第 2 个行块, 行坐标从 2 开始.
    assert(a(0, 3, 0) == make_coord(2, 3));
    assert(a(0, 0, 1) == make_coord(2, 4));
}
