/* demo-meta
{
  "id": "cute.arch.layout_k_sw32_atom",
  "learned": false,
  "title": "Layout_K_SW32_Atom - K 连续的 32 字节基本布局",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Layout_K_SW32_Atom": "给出 GMMA 共享内存布局的基本单元. 第 1 轴为连续方向, 以 32 字节为重排宽度."
  },
  "knowledge_points": [
    "将 float 换成 half, 连续轴的元素数从 8 增至 16, 总字节数不变.",
    "实际 warp 按布局映射写入共享内存并读回每个逻辑位置, 验证重排未产生地址冲突."
  ],
  "prerequisites": [
    "cute.layout.size",
    "cutlass.numeric.half_t",
    "cute.layout.cosize"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

__global__ void probe() {
    using F = GMMA::Layout_K_SW32_Atom<float>;
    using H = GMMA::Layout_K_SW32_Atom<cutlass::half_t>;
    static_assert(size<1>(F{}) == 8);
    static_assert(size<1>(H{}) == 16);
    static_assert(size(F{}) * sizeof(float) == size(H{}) * sizeof(cutlass::half_t));
    constexpr F mapping{};
    __shared__ float storage[cosize(mapping)];
    int lane = threadIdx.x;
    for (int i = lane; i < size(mapping); i += 32) storage[mapping(i)] = float(i);
    __syncwarp();
    for (int i = lane; i < size(mapping); i += 32) assert(storage[mapping(i)] == float(i));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
