/* demo-meta
{
  "id": "cute.algorithm.gemm_reduce_scatter",
  "learned": false,
  "title": "组合 · 把 GEMM 的部分和送到拥有输出行的 rank",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "把 K 分给两个逻辑 rank, 各用 gemm 产生完整的行列部分和.",
    "用 local_tile 取每个目的 rank 的行块, 将两个部分和相加并加一次按列偏置, 与完整 GEMM 核对. 本例用单机主机缓冲模拟 rank."
  ],
  "prerequisites": [
    "cute.algorithm.gemm",
    "cute.algorithm.clear",
    "cute.tensor.local_tile",
    "cute.tensor.data",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto a = make_tensor<int>(make_shape(_4{}, _4{}));
    auto b = make_tensor<int>(make_shape(_2{}, _4{}));
    auto left = make_tensor<int>(make_shape(_4{}, _2{}));
    auto right = make_tensor<int>(make_shape(_4{}, _2{}));
    auto reference = make_tensor<int>(make_shape(_4{}, _2{}));
    for (int m = 0; m < 4; ++m)
        for (int k = 0; k < 4; ++k) a(m,k) = 2*m+k+1;
    for (int n = 0; n < 2; ++n)
        for (int k = 0; k < 4; ++k) b(n,k) = n-2*k;
    auto ak = make_shape(_4{}, _2{});
    auto bk = make_shape(_2{}, _2{});
    clear(left);
    clear(right);
    clear(reference);
    gemm(local_tile(a, ak, make_coord(0, 0)),
         local_tile(b, bk, make_coord(0, 0)), left);
    gemm(local_tile(a, ak, make_coord(0, 1)),
         local_tile(b, bk, make_coord(0, 1)), right);
    gemm(a, b, reference);
    int bias[] = {5, -7};
    auto row_bias = make_tensor(bias+0, make_layout(make_shape(_2{}, _2{}), make_stride(_0{}, _1{})));
    for (int owner = 0; owner < 2; ++owner) {
        auto dims = make_shape(_2{}, _2{});
        auto where = make_coord(owner, 0);
        auto a_part = local_tile(left, dims, where);
        auto b_part = local_tile(right, dims, where);
        auto shard = make_tensor<int>(dims);
        assert(a_part.data() == &left(owner*2, 0));
        for (int col = 0; col < 2; ++col)
            for (int row = 0; row < 2; ++row) {
                shard(row,col) = a_part(row,col) + b_part(row,col) + row_bias(row,col);
                assert(shard(row,col) == reference(owner*2+row,col) + bias[col]);
            }
    }
}
