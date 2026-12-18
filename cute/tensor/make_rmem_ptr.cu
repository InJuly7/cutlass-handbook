/* demo-meta
{
  "id": "cute.tensor.make_rmem_ptr",
  "learned": false,
  "title": "make_rmem_ptr - 普通指针的默认空间",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_rmem_ptr": "标记寄存器空间指针"
  },
  "knowledge_points": [
    "CuTe 把未标为全局或共享空间的普通指针视为寄存器空间指针. 再次标记会返回原指针."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    int x = 3;
    auto ptr = make_rmem_ptr(&x);
    assert(ptr == &x && *ptr == 3);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
