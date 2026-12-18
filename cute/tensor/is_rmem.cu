/* demo-meta
{
  "id": "cute.tensor.is_rmem",
  "learned": false,
  "title": "is_rmem - 核对寄存器张量的地址空间标签",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "is_rmem": "通过指针或张量引擎的类型检查寄存器视图. 显式 GMEM 和 SMEM 标记会给出 false."
  },
  "knowledge_points": [
    "用真实全局, 共享和线程私有地址构造三个张量, 编译期识别地址标签并用相同值验证三个视图."
  ],
  "prerequisites": [
    "cute.tensor.make_gmem_ptr",
    "cute.tensor.make_smem_ptr",
    "cute.tensor.make_rmem_ptr",
    "cute.tensor.make_tensor",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

__global__ void probe(int* values) {
    __shared__ int memory[32];
    int lane = threadIdx.x;
    int sample = lane;
    auto global = cute::make_tensor(cute::make_gmem_ptr(values + lane), cute::make_layout(cute::_1{}));
    auto shared = cute::make_tensor(cute::make_smem_ptr(memory + lane), cute::make_layout(cute::_1{}));
    auto reg = cute::make_tensor(cute::make_rmem_ptr(&sample), cute::make_layout(cute::_1{}));
    static_assert(!cute::is_rmem<decltype(global)>::value);
    static_assert(!cute::is_rmem<decltype(shared)>::value);
    static_assert(cute::is_rmem<decltype(reg)>::value);
    global(0) = shared(0) = reg(0);
    assert(global(0) == lane && shared(0) == lane);
}

int main() {
    int* values = nullptr;
    assert(cudaMalloc(&values, 32 * sizeof(int)) == cudaSuccess);
    probe<<<1, 32>>>(values);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(cudaFree(values) == cudaSuccess);
}
