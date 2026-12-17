/* demo-meta
{
  "id": "cute.algorithm.paged_mla",
  "learned": false,
  "title": "组合 · 通过页表读取压缩 KV 并完成两次乘法",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "页表反转两个物理页的访问顺序, 最后一页只取一个 token.",
    "内容分数与位置分数在同一累加片段相加. 归一化后对压缩 KV 做加权并与逐项参考对照."
  ],
  "prerequisites": [
    "cute.algorithm.gemm",
    "cute.algorithm.online_attention",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr int page_table[] = {1, 0};
    const double physical[] = {2, 1, -1, 80, 90, 70, 1, -2, 2, 3, 0, 1};
    auto pages = make_tensor(physical + 0,
        make_layout(make_shape(_2{}, _2{}, _3{}), make_stride(_6{}, _3{}, _1{})));
    auto latent = make_tensor<double>(make_shape(_3{}, _2{}));
    auto transposed = make_tensor<double>(make_shape(_2{}, _3{}));
    auto rope = make_tensor<double>(make_shape(_3{}, _1{}));
    for (int token = 0; token < 3; ++token) {
        int page = page_table[token / 2], offset = token % 2;
        for (int d = 0; d < 2; ++d)
            transposed(d, token) = latent(token, d) = pages(page, offset, d);
        rope(token, 0) = pages(page, offset, 2);
    }
    auto q = make_tensor<double>(make_shape(_1{}, _2{}));
    auto q_rope = make_tensor<double>(make_shape(_1{}, _1{}));
    q(0,0) = 1;
    q(0,1) = -1;
    q_rope(0,0) = 0.5;
    auto score = make_tensor<double>(make_shape(_1{}, _3{}));
    auto out = make_tensor<double>(make_shape(_1{}, _2{}));
    clear(score);
    clear(out);
    gemm(q, latent, score);
    gemm(q_rope, rope, score);
    assert(score(0,0) == 4 && score(0,1) == 3.5 && score(0,2) == 0.5);
    const double weights[] = {std::exp(4.0), std::exp(3.5), std::exp(0.5)};
    double denominator = weights[0] + weights[1] + weights[2];
    for (int i = 0; i < 3; ++i) score(0,i) = std::exp(score(0,i)) / denominator;
    gemm(score, transposed, out);
    assert(std::abs(out(0,0) - (weights[0] + 3*weights[1] + 2*weights[2]) / denominator) < 1e-12);
    assert(std::abs(out(0,1) - (-2*weights[0] + weights[2]) / denominator) < 1e-12);
}
