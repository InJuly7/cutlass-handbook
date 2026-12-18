/* demo-meta
{
  "id": "cutlass.runtime.synclog_setup",
  "learned": false,
  "title": "cutlass::arch::synclog_setup - 准备设备同步日志",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "cuda_rdc": true,
  "lesson": "primitive",
  "primitives": {
    "cutlass::arch::synclog_setup": "启用 CUTLASS_ENABLE_SYNCLOG 后为可见设备分配或清零同步日志缓冲区."
  },
  "knowledge_points": [
    "两次初始化保留同一缓冲地址. 模拟已写入一字后再次初始化, 核对写入计数清零."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#define CUTLASS_ENABLE_SYNCLOG
#include <cutlass/arch/synclog.hpp>

void check(cudaError_t status) { assert(status == cudaSuccess); }

int main() {
    cutlass::arch::synclog_setup();
    uint32_t* first = nullptr;
    check(cudaMemcpyFromSymbol(&first, cutlass::arch::synclog_buf, sizeof(first)));
    assert(first);
    uint32_t used = 1;
    check(cudaMemcpy(first, &used, sizeof(used), cudaMemcpyHostToDevice));

    cutlass::arch::synclog_setup();
    uint32_t* current = nullptr;
    check(cudaMemcpyFromSymbol(&current, cutlass::arch::synclog_buf, sizeof(current)));
    assert(current == first);
    check(cudaMemcpy(&used, current, sizeof(used), cudaMemcpyDeviceToHost));
    assert(used == 0);
}
