/* demo-meta
{
  "id": "cute.arch.layout_mn_sw128",
  "learned": false,
  "title": "Layout_MN_SW128_Atom - 128 字节重排的连续方向",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Layout_MN_SW128_Atom": "构造 MN 方向连续的共享内存布局原子"
  },
  "knowledge_points": [
    "以 float 为单位时, 连续轴有 32 个元素. MN 对应第 0 轴.",
    "实际 warp 按布局映射写入共享内存并读回每个逻辑位置, 验证重排未产生地址冲突."
  ],
  "prerequisites": [
    "cute.layout.swizzle",
    "cute.layout.size",
    "cute.layout.cosize"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

__global__ void probe() {
    using L = GMMA::Layout_MN_SW128_Atom<float>;
    static_assert(size<0>(L{}) * sizeof(float) == 128);
    constexpr L mapping{};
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
