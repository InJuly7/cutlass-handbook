/* demo-meta
{
  "id": "cute.layout.padding",
  "learned": false,
  "title": "行尾补一格要分配多少空间?",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "tags": [
    "lei",
    "padding"
  ],
  "knowledge_points": [
    "make_stride(5,1) 让 3x4 矩阵每行起点相隔 5 个元素",
    "size 为 12, cosize 为 14, 最后一行末尾无需再留空位"
  ],
  "prerequisites": [
    "cute.layout.transpose"
  ],
  "references": [
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_swizzle_preview/cute_swizzle_preview.cu#L176-L178",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L494-L499",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L112-L113"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr auto layout = make_layout(make_shape(_3{}, _4{}), make_stride(_5{}, _1{}));
    static_assert(size(layout) == 12 && cosize(layout) == 14);
    int storage[cosize(layout)]{};
    auto view = make_tensor(storage + 0, layout);
    for (int i = 0; i < size(view); ++i) view(i) = 1;
    for (int i = 0; i < cosize(layout); ++i)
        assert(storage[i] == (i % 5 == 4 ? 0 : 1));
}
