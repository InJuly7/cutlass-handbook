/* demo-meta
{
  "id": "cutlass.reference.block_fill_random_gaussian",
  "learned": false,
  "title": "BlockFillRandomGaussian · 用固定种子填充设备缓冲区",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "BlockFillRandomGaussian": "向连续设备元素写入由指定种子、均值和标准差控制的高斯样本."
  },
  "knowledge_points": [
    "重复使用相同种子得到相同序列. 标准差设为 0 时, 所有样本等于指定均值."
  ],
  "prerequisites": [
    "cutlass.runtime.block_fill_uniform"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/util/reference/device/tensor_fill.h>

void check(cudaError_t status) { assert(status == cudaSuccess); }

int main() {
    constexpr int count = 32;
    float* first;
    float* second;
    check(cudaMallocManaged(&first, count * sizeof(float)));
    check(cudaMallocManaged(&second, count * sizeof(float)));
    cutlass::reference::device::BlockFillRandomGaussian(first, count, 17, 0.f, 1.f, 8);
    cutlass::reference::device::BlockFillRandomGaussian(second, count, 17, 0.f, 1.f, 8);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < count; ++i) assert(first[i] == second[i]);

    cutlass::reference::device::BlockFillRandomGaussian(second, count, 17, 2.f, 0.f, 8);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < count; ++i) assert(second[i] == 2.f);
    check(cudaFree(first));
    check(cudaFree(second));
}
