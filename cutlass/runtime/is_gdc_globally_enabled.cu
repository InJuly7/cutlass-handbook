/* demo-meta
{
  "id": "cutlass.runtime.is_gdc_globally_enabled",
  "learned": false,
  "title": "IsGdcGloballyEnabled · 查询当前设备编译是否开启 GDC",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "IsGdcGloballyEnabled": "查询当前设备编译是否开启 GDC"
  },
  "knowledge_points": [
    "针对 sm_90a 在设备编译通道开启 GDC，运行时核对设备结果，同时核对主机编译通道的值。"
  ],
  "prerequisites": [],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#define CUTLASS_ENABLE_GDC_FOR_SM90
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/grid_dependency_control.h>

__global__ void query(int* result) {
    if (threadIdx.x == 0) *result = cutlass::arch::IsGdcGloballyEnabled;
}

int main() {
    assert(!cutlass::arch::IsGdcGloballyEnabled);
    int* result;
    auto status = cudaMallocManaged(&result, sizeof(int));
    assert(status == cudaSuccess);
    *result = -1;
    query<<<1, 32>>>(result);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess && *result == 1);
    status = cudaFree(result);
    assert(status == cudaSuccess);
}
