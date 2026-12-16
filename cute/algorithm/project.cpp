/* demo-meta
{
  "id": "cute.algorithm.project",
  "learned": false,
  "title": "用一个 CTA 坐标同时切出 A, B, C",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "tags": [
    "lei",
    "project"
  ],
  "knowledge_points": [
    "make_coord 固定块号, select 从 (M,N,K) 提取矩阵形状. Step 用 X 跳过与矩阵无关的轴",
    "local_tile 固定输出块, 保留两个 K 块. clear 只做一次, 两次 gemm 累加到同一片段"
  ],
  "prerequisites": [
    "cute.algorithm.sgemm"
  ],
  "references": [
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L63-L72",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L99-L101",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L107-L109"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto shape = make_shape(_4{}, _6{}, _4{});
    auto a = make_tensor<float>(select<0, 2>(shape));
    auto b = make_tensor<float>(select<1, 2>(shape));
    auto c = make_tensor<float>(select<0, 1>(shape));
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 4; ++k) a(i,k) = i + k;
    for (int j = 0; j < 6; ++j)
        for (int k = 0; k < 4; ++k) b(j,k) = j - k;
    fill(c, -1.f);
    auto tile = make_shape(_2{}, _2{}, _2{});
    auto block = make_coord(1, 2, _);
    auto x = local_tile(a, tile, block, Step<_1, X, _1>{});
    auto y = local_tile(b, tile, block, Step<X, _1, _1>{});
    auto z = local_tile(c, tile, block, Step<_1, _1, X>{});
    static_assert(size<2>(x) == 2 && size<2>(y) == 2);
    auto acc = make_fragment_like(z);
    clear(acc);
    for (int k = 0; k < size<2>(x); ++k)
        gemm(x(_, _, k), y(_, _, k), acc);
    copy(acc, z);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 6; ++j) {
            float dot = 0;
            for (int k = 0; k < 4; ++k) dot += a(i,k) * b(j,k);
            assert(c(i,j) == (i >= 2 && j >= 4 ? dot : -1.f));
        }
}
