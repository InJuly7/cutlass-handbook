/* demo-meta
{
  "id": "cute.algorithm.cooperative_copy",
  "learned": false,
  "title": "cooperative_copy · 按线程编号协作搬运整个 tile",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cooperative_copy": "按线程编号协作搬运整个 tile"
  },
  "knowledge_points": [
    "一个 warp 合作搬运 128 个连续 int, 各 lane 校验对应的四个共享内存元素."
  ],
  "prerequisites": [
    "cute.tensor.make_gmem_ptr",
    "cute.tensor.make_smem_ptr",
    "cute.tensor.make_tensor"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/algorithm/cooperative_copy.hpp>

__global__ void probe(int const* input) {
    alignas(16) __shared__ int buffer[128];
    auto src = cute::make_tensor(cute::make_gmem_ptr(input), cute::_128{});
    auto dst = cute::make_tensor(cute::make_smem_ptr(buffer), cute::_128{});
    cute::cooperative_copy<32>(threadIdx.x, src, dst);
    __syncwarp();
    for (int i = int(threadIdx.x); i < 128; i += 32)
        assert(buffer[i] == 3 * i + 5);
}

int main() {
    int* input = nullptr;
    auto status = cudaMallocManaged(&input, 128 * sizeof(int));
    assert(status == cudaSuccess);
    for (int i = 0; i < 128; ++i) input[i] = 3 * i + 5;
    probe<<<1, 32>>>(input);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(input);
    assert(status == cudaSuccess);
}
