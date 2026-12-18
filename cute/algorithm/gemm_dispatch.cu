/* demo-meta
{
  "id": "cute.algorithm.gemm_dispatch",
  "learned": false,
  "title": "gemm - 由输入与输出的秩选择乘加形式",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "gemm": "根据 A, B, C 的秩选择线程本地乘加形式."
  },
  "knowledge_points": [
    "(V) x (V) -> (V): 默认标量乘加在 V=1 的片段上累加.",
    "(M) x (N) -> (M,N): 外积将 A, B 的每对元素相乘并累加.",
    "(V,M) x (V,N) -> (V,M,N): 显式保留每线程的值轴 V.",
    "(V,M,K) x (V,N,K) -> (V,M,N): 保留值轴并沿 K 累加, 默认标量原子要求 V=1."
  ],
  "prerequisites": [
    "cute.algorithm.gemm"
  ],
  "continuation_of": "cute.algorithm.gemm"
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    {
        auto a = make_tensor<float>(make_shape(_1{}));
        auto b = make_tensor<float>(make_shape(_1{}));
        auto c = make_tensor<float>(make_shape(_1{}));
        a(0) = 2; b(0) = 3; c(0) = 5;
        gemm(a, b, c);
        assert(c(0) == 11);
    }
    {
        auto a = make_tensor<float>(make_shape(_2{}));
        auto b = make_tensor<float>(make_shape(_2{}));
        auto c = make_tensor<float>(make_shape(_2{}, _2{}));
        a(0) = 2; a(1) = 3;
        b(0) = 4; b(1) = 5;
        fill(c, 1.f);
        gemm(a, b, c);
        assert(c(0,0) == 9 && c(0,1) == 11);
        assert(c(1,0) == 13 && c(1,1) == 16);
    }
    {
        auto a = make_tensor<float>(make_shape(_1{}, _2{}));
        auto b = make_tensor<float>(make_shape(_1{}, _2{}));
        auto c = make_tensor<float>(make_shape(_1{}, _2{}, _2{}));
        a(0,0) = 2; a(0,1) = 3;
        b(0,0) = 4; b(0,1) = 5;
        fill(c, 1.f);
        gemm(a, b, c);
        assert(c(0,0,1) == 11 && c(0,1,0) == 13);
    }
    {
        auto a = make_tensor<float>(make_shape(_1{}, _2{}, _2{}));
        auto b = make_tensor<float>(make_shape(_1{}, _2{}, _2{}));
        auto c = make_tensor<float>(make_shape(_1{}, _2{}, _2{}));
        a(0,0,0) = 2; a(0,0,1) = 3;
        a(0,1,0) = 4; a(0,1,1) = 5;
        b(0,0,0) = 6; b(0,0,1) = 7;
        b(0,1,0) = 8; b(0,1,1) = 9;
        fill(c, 1.f);
        gemm(a, b, c);
        assert(c(0,0,0) == 34 && c(0,0,1) == 44);
        assert(c(0,1,0) == 60 && c(0,1,1) == 78);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
