/* demo-meta
{
  "id": "cute.arch.sm75_u16x4_ldsm_t",
  "learned": false,
  "title": "SM75_U16x4_LDSM_T · 按转置映射加载 2 个共享内存矩阵",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM75_U16x4_LDSM_T": "按转置映射加载 2 个共享内存矩阵"
  },
  "knowledge_points": [
    "一个 warp 读 2 个 8×8 矩阵. 各 lane 校验每个 32 位寄存器的低、高 16 位, 对应源矩阵同列的两个元素."
  ],
  "prerequisites": [
    "cute.arch.s_registers",
    "cute.atom.d_registers",
    "cute.algorithm.copy",
    "cute.arch.sm75_u16x2_ldsm_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/arch/copy_sm75.hpp>
#include <type_traits>

using Operation = cute::SM75_U16x4_LDSM_T;
using SharedRow = std::remove_extent_t<Operation::SRegisters>;

__global__ void probe() {
    alignas(16) __shared__ uint16_t matrix[128];
    unsigned lane = threadIdx.x;
    for (unsigned i = lane; i < 128; i += 32)
        matrix[i] = uint16_t(i + 1);
    __syncwarp();
    auto const* row = reinterpret_cast<SharedRow const*>(matrix + 8 * (lane % 16));
    Operation::DRegisters packed;
    Operation::copy(*row, packed[0], packed[1]);
    for (unsigned i = 0; i < 2; ++i) {
        unsigned first = i * 64 + 2 * (lane % 4) * 8 + lane / 4 + 1;
        assert(packed[i] == (first | ((first + 8) << 16)));
    }
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
