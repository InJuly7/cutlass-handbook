/* demo-meta
{
  "id": "cute.tensor.make_gmem_ptr",
  "learned": false,
  "title": "make_gmem_ptr - 全局内存指针标签",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_gmem_ptr": "标记全局内存指针"
  },
  "knowledge_points": [
    "每个线程包装全局内存中的一个地址并写入, 主机核对原始缓冲区的 32 个值. 包装只改变指针类型."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

__global__ void probe(int* values) {
    int lane = threadIdx.x;
    auto wrapped = make_gmem_ptr(values + lane);
    static_assert(!std::is_same_v<decltype(wrapped), int*>);
    static_assert(sizeof(wrapped) == sizeof(values));
    *wrapped = 3 * lane;
}

int main() {
    int* values = nullptr;
    assert(cudaMallocManaged(&values, 32 * sizeof(int)) == cudaSuccess);
    probe<<<1, 32>>>(values);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < 32; ++i) assert(values[i] == 3 * i);
    assert(cudaFree(values) == cudaSuccess);
}
