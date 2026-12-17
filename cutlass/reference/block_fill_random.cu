/* demo-meta
{
  "id": "cutlass.reference.block_fill_random",
  "learned": false,
  "title": "BlockFillRandom · 按分布配置选择设备填充方式",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "BlockFillRandom": "通过 Distribution 的标签把同一缓冲区填充入口分发到不同的生成器."
  },
  "knowledge_points": [
    "对同一缓冲区切换均匀分布和高斯分布. 用退化的分布核对两次写入的值."
  ],
  "prerequisites": [
    "cutlass.reference.distribution",
    "cutlass.reference.block_fill_random_gaussian"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/util/reference/device/tensor_fill.h>

void check(cudaError_t code) { assert(code == cudaSuccess); }

int main() {
    constexpr int count = 32;
    float* values;
    check(cudaMallocManaged(&values, count * sizeof(float)));

    cutlass::Distribution dist;
    dist.set_uniform(3.0, 3.0, 8);
    cutlass::reference::device::BlockFillRandom(values, count, 17, dist);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < count; ++i) assert(values[i] == 3.f);

    dist.set_gaussian(-2.0, 0.0, 8);
    cutlass::reference::device::BlockFillRandom(values, count, 17, dist);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < count; ++i) assert(values[i] == -2.f);
    check(cudaFree(values));
}
