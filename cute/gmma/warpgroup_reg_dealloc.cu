/* demo-meta
{
  "id": "cute.gmma.warpgroup_reg_dealloc",
  "learned": false,
  "title": "warpgroup_reg_dealloc - 减少每线程的寄存器预算",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "warpgroup_reg_dealloc": "在 Hopper 上为整个 warpgroup 减少寄存器预算. 模板参数是调整后的每线程寄存器数."
  },
  "knowledge_points": [
    "完整 warpgroup 将预算调整到 24 个寄存器, 并继续写出 128 个元素. 主机核对每个线程的输出."
  ],
  "prerequisites": [
    "cutlass.pipeline.warpgroup_size"
  ],
  "warp_reason": "setmaxnreg 要求完整的四个 warp 一致参与."
}
*/
#include <cassert>
#include <cutlass/arch/reg_reconfig.h>

__global__ __launch_bounds__(128, 1) void probe(int* output) {
    cutlass::arch::warpgroup_reg_dealloc<24>();
    output[threadIdx.x] = 3 * int(threadIdx.x);
}

int main() {
    cudaFuncAttributes properties{};
    assert(cudaFuncGetAttributes(&properties, probe) == cudaSuccess);
    assert(properties.numRegs >= 24);
    int* output = nullptr;
    assert(cudaMallocManaged(&output, 128 * sizeof(int)) == cudaSuccess);
    probe<<<1, 128>>>(output);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < 128; ++i) assert(output[i] == 3 * i);
    assert(cudaFree(output) == cudaSuccess);
}
