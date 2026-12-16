/* demo-meta
{
  "id": "cute.algorithm.bounds",
  "learned": false,
  "title": "输入越界补零, 输出越界保留原值",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "tags": [
    "lei",
    "bounds"
  ],
  "knowledge_points": [
    "步长 (1,0) 让同一行共享谓词. clear 后用 copy_if 跳过无效行, K 尾部另做判断",
    "axpby 的第五个参数控制写回, 无效的 C 坐标保持哨兵值"
  ],
  "prerequisites": [
    "cute.algorithm.project",
    "cute.copy.tail"
  ],
  "references": [
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L182-L189",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L242-L243",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L256-L261",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L309-L311"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto shape = make_shape(_3{}, _2{});
    auto a = make_tensor<float>(shape);
    auto x = make_fragment_like(a);
    auto mask = make_tensor<bool>(shape, make_stride(_1{}, _0{}));
    static_assert(cosize(mask.layout()) == 3);
    for (int i = 0; i < 3; ++i) mask(i,0) = i < 2;
    fill(a, 5.f);
    clear(x);
    for (int k = 0; k < 2; ++k)
        if (k < 1) copy_if(mask(_, k), a(_, k), x(_, k));
    auto b = make_tensor<float>(shape);
    fill(b, 2.f);
    auto c = make_tensor<float>(make_shape(_3{}, _3{}));
    auto acc = make_fragment_like(c);
    clear(acc);
    gemm(x, b, acc);
    auto valid = make_tensor<bool>(cute::shape(c));
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            assert(acc(i,j) == (i < 2 ? 10.f : 0.f));
            valid(i,j) = i < 2 && j < 2;
        }
    fill(c, -1.f);
    axpby(2.f, acc, 1.f, c, valid);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            assert(c(i,j) == (i < 2 && j < 2 ? 19.f : -1.f));
}
