/* demo-meta
{
  "id": "cute.algorithm.sgemm",
  "learned": false,
  "title": "验证 CuTe 的 B(N,K) 和写回公式",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "tags": [
    "cutlass",
    "sgemm",
    "lei"
  ],
  "knowledge_points": [
    "gemm 对 A 与 B 的第二维做内积, 累加到已清零的片段",
    "axpby 计算 alpha * acc + beta * C, 用非零 beta 检查旧值"
  ],
  "prerequisites": [
    "cute.atom.k_tiles",
    "cute.algorithm.tiled_copy"
  ],
  "references": [
    "https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/cute/tutorial/sgemm_1.cu#L210-L244",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L292-L294",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L306-L307"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto a = make_tensor<float>(make_shape(_2{}, _3{}));
    auto b = make_tensor<float>(make_shape(_4{}, _3{}));
    auto c = make_tensor<float>(make_shape(_2{}, _4{}));
    for (int m = 0; m < 2; ++m)
        for (int k = 0; k < 3; ++k) a(m,k) = m + k;
    for (int n = 0; n < 4; ++n)
        for (int k = 0; k < 3; ++k) b(n,k) = 2 * n + k;
    fill(c, 3.0f);
    auto acc = make_fragment_like(c);
    clear(acc);
    gemm(a, b, acc);
    axpby(2.0f, acc, -1.0f, c);
    for (int m = 0; m < 2; ++m)
        for (int n = 0; n < 4; ++n) {
            // 展开三个 k 项, sum(k)=3, sum(k*k)=5.
            int dot = 6*m*n + 3*m + 6*n + 5;
            assert(c(m,n) == 2*dot - 3);
        }
}
