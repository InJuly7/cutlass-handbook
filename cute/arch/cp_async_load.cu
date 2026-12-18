/* demo-meta
{
  "id": "cute.arch.cp_async_load",
  "learned": false,
  "title": "SM80_CP_ASYNC_CACHEALWAYS - 异步复制的访问宽度",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM80_CP_ASYNC_CACHEALWAYS": "发起全局到共享内存的异步复制"
  },
  "knowledge_points": [
    "每个 lane 通过 cachealways 异步复制一个 int4, 提交并等待后逐分量验证结果."
  ],
  "prerequisites": [
    "cute.atom.d_registers",
    "cute.arch.s_registers",
    "cute.arch.cp_async_wait"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe(int4 const* source) {
    __shared__ int4 tile[32];
    int lane = threadIdx.x;
    using Load = SM80_CP_ASYNC_CACHEALWAYS<int4>;
    static_assert(sizeof(Load::SRegisters) == 16 && sizeof(Load::DRegisters) == 16);
    Load::copy(source[lane], tile[lane]);
    cp_async_fence();
    cp_async_wait<0>();
    auto result = tile[lane];
    assert(result.x == lane && result.y == lane+1);
    assert(result.z == lane+2 && result.w == lane+3);
}

int main() {
    int4* source = nullptr;
    assert(cudaMallocManaged(&source, 32 * sizeof(int4)) == cudaSuccess);
    for (int i = 0; i < 32; ++i) source[i] = make_int4(i, i+1, i+2, i+3);
    probe<<<1, 32>>>(source);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(cudaFree(source) == cudaSuccess);
}
