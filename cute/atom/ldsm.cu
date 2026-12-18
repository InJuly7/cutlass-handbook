/* demo-meta
{
  "id": "cute.atom.ldsm",
  "learned": false,
  "title": "SM75_U32x4_LDSM_N - warp 从共享内存加载四块矩阵",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM75_U32x4_LDSM_N": "按非转置方式从共享内存加载矩阵片段的操作类型"
  },
  "knowledge_points": [
    "32 个线程为四个 8x8 矩阵提供行地址; 每个线程读出四个打包的 32 位寄存器, 逐个核对两个 16 位值."
  ],
  "prerequisites": [
    "cute.atom.d_registers",
    "cute.tensor.uint128",
    "cute.algorithm.copy"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

__global__ void probe() {
    using namespace cute;
    using Load = SM75_U32x4_LDSM_N;
    alignas(16) __shared__ uint16_t matrices[4][8][8];
    int lane = threadIdx.x;
    for (int k = lane; k < 256; k += 32)
        matrices[k / 64][(k / 8) % 8][k % 8] = k + 1;
    __syncwarp();
    uint32_t words[4]{};
    auto const& address = *reinterpret_cast<uint128_t const*>(&matrices[lane / 8][lane % 8][0]);
    Load::copy(address, words[0], words[1], words[2], words[3]);
    for (int matrix = 0; matrix < 4; ++matrix) {
        int first = matrix * 64 + (lane / 4) * 8 + (lane % 4) * 2 + 1;
        assert((words[matrix] & 0xffffu) == first);
        assert((words[matrix] >> 16) == first + 1);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
