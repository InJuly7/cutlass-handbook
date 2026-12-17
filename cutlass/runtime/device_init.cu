/* demo-meta
{
  "id": "cutlass.runtime.device_init",
  "learned": false,
  "title": "cute::device_init · 选择并检查 CUDA 设备",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::device_init": "选择指定 CUDA 设备并查询显存与设备信息。quiet 参数控制设备信息输出。"
  },
  "knowledge_points": [
    "选择最后一个可见设备并关闭打印，再读取当前设备编号核对。"
  ],
  "prerequisites": [],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/util/helper_cuda.hpp>

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 1;

    const int requested = count - 1;
    cute::device_init(requested, true);
    int current = -1;
    assert(cudaGetDevice(&current) == cudaSuccess && current == requested);
}
