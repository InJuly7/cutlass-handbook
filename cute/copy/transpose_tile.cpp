/* demo-meta
{
  "id": "cute.copy.transpose_tile",
  "learned": false,
  "title": "转置时如何保护右下角的残块?",
  "standard": "c++17",
  "section": "cute/copy",
  "kind": "host",
  "tags": [
    "lei",
    "transpose",
    "copy_if"
  ],
  "knowledge_points": [
    "同一输出缓冲区用列主序 (M,N) 写入, 再按行主序 (N,M) 读出",
    "local_partition 对齐数据和坐标, 两次 copy_if 用相同的行列谓词保护读写"
  ],
  "prerequisites": [
    "cute.layout.transpose",
    "cute.copy.tail"
  ],
  "references": [
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L82-L89",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L21-L26",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L48-L55",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L59-L60"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto shape = make_shape(_4{}, _6{});
    auto src = make_tensor<int>(make_layout(shape, GenRowMajor{}));
    int storage[24]{};
    auto dst = make_tensor(storage + 0, make_layout(shape, GenColMajor{}));
    auto ids = make_identity_tensor(shape);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 6; ++j) src(i,j) = 10*i + j + 1;
    auto threads = make_layout(make_shape(_2{}, _2{}));
    for (int t = 0; t < size(threads); ++t) {
        auto x = local_partition(src, threads, t);
        auto y = local_partition(dst, threads, t);
        auto pos = local_partition(ids, threads, t);
        auto frag = make_tensor_like(x);
        auto valid = make_tensor<bool>(cute::shape(frag));
        for (int i = 0; i < size(valid); ++i)
            valid(i) = get<0>(pos(i)) < 3 && get<1>(pos(i)) < 5;
        copy_if(valid, x, frag);
        copy_if(valid, frag, y);
    }
    auto out = make_tensor(storage + 0, make_layout(make_shape(_6{}, _4{}), GenRowMajor{}));
    for (int j = 0; j < 6; ++j)
        for (int i = 0; i < 4; ++i)
            assert(out(j,i) == (i < 3 && j < 5 ? src(i,j) : 0));
}
