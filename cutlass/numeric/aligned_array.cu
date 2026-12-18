/* demo-meta
{
  "id": "cutlass.numeric.aligned_array",
  "learned": false,
  "title": "AlignedArray - 对齐由类型保证",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "AlignedArray": "固定元素数和对齐要求, 可作为一次向量访问的类型"
  },
  "knowledge_points": [
    "连续 4 个 float 共 16 字节, 本例类型的对齐要求也为 16 字节.",
    "warp 内每个线程使用独立的 16 字节对齐共享数组, 并读取相邻线程写入的值."
  ],
  "prerequisites": [
    "cutlass.numeric.array"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/array.h>

using namespace cute;

__global__ void probe() {
    using Pack = cutlass::AlignedArray<float, 4>;
    static_assert(sizeof(Pack) == 16);
    static_assert(alignof(Pack) == 16);
    __shared__ Pack packs[32];
    int lane = threadIdx.x;
    assert(reinterpret_cast<uintptr_t>(&packs[lane]) % 16 == 0);
    for (int i = 0; i < 4; ++i) packs[lane][i] = float(4 * lane + i);
    __syncwarp();
    assert(packs[lane ^ 1][3] == float(4 * (lane ^ 1) + 3));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
