/* demo-meta
{
  "id": "cutlass.arch.ldsm",
  "learned": false,
  "title": "cutlass::arch::ldsm · 从共享内存加载 warp 矩阵片段",
  "standard": "c++17",
  "section": "cutlass/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::arch::ldsm": "选择行主序或列主序和矩阵数，用一个 warp 将若干个 8×8 的 16 位矩阵加载到每线程的 32 位寄存器。"
  },
  "knowledge_points": [
    "行主序 x1 路径中，lane 的输出为两个相邻的 16 位值。核对所有 32 个 lane 的打包值及顺序。"
  ],
  "prerequisites": [
    "cutlass.numeric.array",
    "cutlass.layout.row_major",
    "cutlass.runtime.device_allocation"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cstdint>
#include <cutlass/arch/memory_sm75.h>
#include <cutlass/util/device_memory.h>

__global__ void load_matrix(unsigned* output) {
    __shared__ __align__(16) uint16_t matrix[64];
    int lane = int(threadIdx.x);
    matrix[2 * lane] = uint16_t(2 * lane + 1);
    matrix[2 * lane + 1] = uint16_t(2 * lane + 2);
    __syncwarp();
    cutlass::Array<unsigned, 1> packed;
    cutlass::arch::ldsm<cutlass::layout::RowMajor, 1>(packed, matrix + 8 * (lane % 8));
    output[lane] = packed[0];
}

int main() {
    cutlass::DeviceAllocation<unsigned> result(32);
    load_matrix<<<1, 32>>>(result.get());
    unsigned output[32]{};
    auto status = cudaMemcpy(output, result.get(), sizeof(output), cudaMemcpyDeviceToHost);
    assert(status == cudaSuccess);
    for (unsigned lane = 0; lane < 32; ++lane)
        assert(output[lane] == ((2 * lane + 1) | ((2 * lane + 2) << 16)));
}
