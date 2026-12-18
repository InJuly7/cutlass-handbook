/* demo-meta
{
  "id": "cute.tensor.make_smem_ptr",
  "learned": false,
  "title": "make_smem_ptr - 共享内存指针标签",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_smem_ptr": "标记共享内存指针"
  },
  "knowledge_points": [
    "每个线程包装共享内存地址并写入, warp 同步后读取相邻线程的数据. 包装只改变指针类型."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

__global__ void probe() {
    __shared__ int values[32];
    int lane = threadIdx.x;
    auto wrapped = make_smem_ptr(values + lane);
    static_assert(!std::is_same_v<decltype(wrapped), int*>);
    static_assert(sizeof(wrapped) == sizeof(int*));
    *wrapped = 3 * lane;
    __syncwarp();
    assert(values[lane ^ 1] == 3 * (lane ^ 1));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
