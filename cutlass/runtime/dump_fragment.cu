/* demo-meta
{
  "id": "cutlass.runtime.dump_fragment",
  "learned": false,
  "title": "cutlass::debug::dump_fragment · 打印选定线程的寄存器片段",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::debug::dump_fragment": "用线程数量、元素上限和步长选择参与打印的片段元素。函数内部有块同步，整个 CTA 都要进入。"
  },
  "knowledge_points": [
    "一个 warp 共同调用。日志包含 lane 0 和 lane 1 的第 0、第 2 个元素。"
  ],
  "prerequisites": [
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/array.h>
#include <cutlass/util/device_dump.h>

__global__ void show_fragment() {
    int base = 10 * int(threadIdx.x);
    cutlass::Array<int, 4> fragment{{base + 1, base + 2, base + 3, base + 4}};
    cutlass::debug::dump_fragment(fragment, 2, 4, 2);
}

int main() {
    show_fragment<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
