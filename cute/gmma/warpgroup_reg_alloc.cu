/* demo-meta
{
  "id": "cute.gmma.warpgroup_reg_alloc",
  "learned": false,
  "title": "warpgroup_reg_alloc - 增加每线程的寄存器预算",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "warpgroup_reg_alloc": "在 Hopper 上为整个 warpgroup 增加寄存器预算. 模板参数是调整后的每线程寄存器数."
  },
  "knowledge_points": [
    "同一个 CTA 中, 第一组释放到每线程 24 个寄存器, 第二组申请到 32 个. 两个完整 warpgroup 都返回并写出各自数据."
  ],
  "prerequisites": [
    "cutlass.pipeline.warpgroup_size",
    "cute.gmma.warpgroup_reg_dealloc"
  ],
  "warp_reason": "寄存器预算由两个完整的 warpgroup 协作重新分配."
}
*/
#include <cassert>
#include <cutlass/arch/reg_reconfig.h>

__global__ __launch_bounds__(256, 1) void probe(int* output) {
    int lane = threadIdx.x;
    if (lane < 128) {
        cutlass::arch::warpgroup_reg_dealloc<24>();
    } else {
        cutlass::arch::warpgroup_reg_alloc<32>();
    }
    output[lane] = lane + 1;
}

int main() {
    cudaFuncAttributes properties{};
    assert(cudaFuncGetAttributes(&properties, probe) == cudaSuccess);
    assert(properties.numRegs >= 28);
    int* output = nullptr;
    assert(cudaMallocManaged(&output, 256 * sizeof(int)) == cudaSuccess);
    probe<<<1, 256>>>(output);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < 256; ++i) assert(output[i] == i + 1);
    assert(cudaFree(output) == cudaSuccess);
}
