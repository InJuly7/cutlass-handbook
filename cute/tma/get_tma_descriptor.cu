/* demo-meta
{
  "id": "cute.tma.get_tma_descriptor",
  "learned": false,
  "title": "get_tma_descriptor - 取出描述符地址",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "get_tma_descriptor": "从传输对象取出其中的描述符指针, 指针的有效期受该对象约束."
  },
  "knowledge_points": [
    "同一个对象两次返回同一地址. 该地址指向描述符, 与数据缓冲区地址不同."
  ],
  "prerequisites": [
    "cute.tma.make_tma_atom"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

int main() {
    auto dims = make_shape(_32{}, _8{});
    int ld = 32;
    auto grid = make_layout(dims, make_stride(_1{}, ld));
    auto shared = tile_to_shape(GMMA::Layout_MN_SW128_Atom<float>{}, dims);
    float* src;
    auto status = cudaMallocManaged(&src, 256 * sizeof(float));
    assert(status == cudaSuccess);
    auto x = make_tensor(make_gmem_ptr(src), grid);
    auto load = make_tma_atom(SM90_TMA_LOAD{}, x, shared, dims);
    auto ptr = load.get_tma_descriptor();
    assert(ptr != nullptr && ptr == load.get_tma_descriptor());
    assert(static_cast<void const*>(ptr) != static_cast<void const*>(src));
    status = cudaFree(src);
    assert(status == cudaSuccess);
}
