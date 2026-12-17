/* demo-meta
{
  "id": "cute.gmma.stsm_transpose_x1",
  "learned": false,
  "title": "SM90_U16x2_STSM_T · 把 warp 寄存器转置存成一个共享矩阵",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_U16x2_STSM_T": "把 warp 寄存器转置存成一个共享矩阵"
  },
  "knowledge_points": [
    "每个 lane 提交一个含两个半字的寄存器, 逐项验证 8×8 目的矩阵的转置位置."
  ],
  "prerequisites": [
    "cute.arch.sm75_u16x2_ldsm_t",
    "cute.gmma.stsm_transpose_x2"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/arch/copy_sm90.hpp>
#include <type_traits>

using Operation = cute::SM90_U16x2_STSM_T;
using SharedRow = std::remove_extent_t<Operation::DRegisters>;

__global__ void probe() {
    alignas(16) __shared__ uint16_t matrix[64];
    unsigned lane = threadIdx.x;
    unsigned first = 2 * lane + 1;
    unsigned packed = first | ((first + 1) << 16);
    auto* row = reinterpret_cast<SharedRow*>(matrix + 8 * (lane % 8));
    Operation::copy(packed, *row);
    __syncwarp();
    for (unsigned index = 2 * lane; index < 2 * lane + 2; ++index)
        assert(matrix[index] == 8 * (index % 8) + index / 8 + 1);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
