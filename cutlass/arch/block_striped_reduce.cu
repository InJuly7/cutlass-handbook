/* demo-meta
{
  "id": "cutlass.arch.block_striped_reduce",
  "learned": false,
  "title": "BlockStripedReduce · 对全局数组执行条带式原子累加",
  "standard": "c++17",
  "section": "cutlass/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "BlockStripedReduce": "对全局数组执行条带式原子累加"
  },
  "knowledge_points": [
    "一个 warp 每 lane 写两个值. 两次 kernel 发射后校验第 i 条带的 lane 位置是 32i+lane."
  ],
  "prerequisites": [
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/array.h>
#include <cutlass/block_striped.h>

using Fragment = cutlass::Array<float, 2>;

__global__ void probe(Fragment* output) {
    int lane = threadIdx.x;
    Fragment values;
    values[0] = lane + 1;
    values[1] = 100 + lane;
    cutlass::BlockStripedReduce<32, Fragment>::reduce(output, values, lane);
}

int main() {
    Fragment* output = nullptr;
    auto status = cudaMallocManaged(&output, 32 * sizeof(Fragment));
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) output[i][0] = output[i][1] = 3.f;
    probe<<<1, 32>>>(output);
    probe<<<1, 32>>>(output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 64; ++i)
        assert(output[i / 2][i % 2] == 3 + 2 * (i < 32 ? i + 1 : i + 68));
    status = cudaFree(output);
    assert(status == cudaSuccess);
}
