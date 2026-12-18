/* demo-meta
{
  "id": "cute.atom.mma_accumulate",
  "learned": false,
  "title": "组合 - 区分乘加的输入片段和输出片段",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "gemm(mma,D,A,B,C) 读取旧 C 并写入 D. 每个线程用 8 个 A 值, 4 个 B 值和 4 个 C 值参与一个 warp 的乘加.",
    "所有 A 值为 2, B 值为 3, C 初值为 5. K 为 16, 独立输出为 101. 再让输出和累加输入共用 D, 结果为 197, 原 C 仍为 5."
  ],
  "prerequisites": [
    "cute.atom.partition_fragment_a",
    "cute.atom.partition_fragment_b",
    "cute.atom.partition_fragment_c",
    "cute.algorithm.gemm"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void accumulate() {
    using H = cutlass::half_t;
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});
    auto lane = mma.get_slice(threadIdx.x);
    auto a = lane.partition_fragment_A(make_tensor<H>(make_shape(_16{}, _16{})));
    auto b = lane.partition_fragment_B(make_tensor<H>(make_shape(_8{}, _16{})));
    auto c = lane.partition_fragment_C(make_tensor<H>(make_shape(_16{}, _8{})));
    auto d = lane.partition_fragment_C(make_tensor<H>(make_shape(_16{}, _8{})));
    static_assert(size(a) == 8 && size(b) == 4 && size(c) == 4);
    fill(a, H(2));
    fill(b, H(3));
    fill(c, H(5));
    gemm(mma, d, a, b, c);
    for (int i = 0; i < size(d); ++i) assert(float(d(i)) == 101.f);
    gemm(mma, d, a, b, d);
    for (int i = 0; i < size(d); ++i) {
        assert(float(d(i)) == 197.f);
        assert(float(c(i)) == 5.f);
    }
}

int main() {
    accumulate<<<1, 32>>>();
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
