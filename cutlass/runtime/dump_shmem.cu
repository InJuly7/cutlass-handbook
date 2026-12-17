/* demo-meta
{
  "id": "cutlass.runtime.dump_shmem",
  "learned": false,
  "title": "cutlass::debug::dump_shmem · 按步长打印共享内存",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::debug::dump_shmem": "以共享缓冲区的起始地址和元素数选择要打印的行。固定版本读取整行 128 字节，缓冲区须覆盖整行。"
  },
  "knowledge_points": [
    "一个 warp 写入 32 个整数。打印日志按步长 2 显示 1 到 31 之间的奇数。"
  ],
  "prerequisites": [],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/util/device_dump.h>

__global__ void show_shared_buffer() {
    __shared__ int values[32];
    values[threadIdx.x] = int(threadIdx.x) + 1;
    cutlass::debug::dump_shmem(values, 32, 2);
}

int main() {
    show_shared_buffer<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
