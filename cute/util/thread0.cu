/* demo-meta
{
  "id": "cute.util.thread0",
  "learned": false,
  "title": "thread0 - 只让整个网格的首线程执行",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "thread0": "在设备端只选中第一个 block 的第一个线程."
  },
  "knowledge_points": [
    "两个 block 各启动一个 warp, 只允许索引 0 的线程写 1."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cute/util/debug.hpp>

__global__ void verify(int* selected) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    selected[index] = cute::thread0();
}

int main() {
    int* selected;
    auto status = cudaMallocManaged(&selected, 64 * sizeof(int));
    assert(status == cudaSuccess);
    verify<<<2, 32>>>(selected);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(selected[0] == 1);
    for (int i = 1; i < 64; ++i) {
        assert(selected[i] == 0);
    }
    status = cudaFree(selected);
    assert(status == cudaSuccess);
}
