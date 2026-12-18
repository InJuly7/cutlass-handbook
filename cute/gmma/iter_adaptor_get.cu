/* demo-meta
{
  "id": "cute.gmma.iter_adaptor_get",
  "learned": false,
  "title": "iter_adaptor::get - 逐层取得被包装的指针",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "iter_adaptor::get": "返回指针适配器内部保存的指针或下一层适配器"
  },
  "knowledge_points": [
    "普通共享指针的一次 get 返回原始地址; 带 swizzle 的共享指针需要逐层解包, 最终地址和原始缓冲区一致."
  ],
  "prerequisites": [
    "cute.tensor.make_smem_ptr",
    "cute.tensor.make_tensor",
    "cute.tensor.data",
    "cute.layout.swizzle",
    "cute.arch.layout_k_sw128",
    "cute.arch.tile_to_shape",
    "cutlass.numeric.half_t"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
using namespace cute;
__global__ void probe() {
    using H = cutlass::half_t;
    alignas(128) __shared__ H storage[512];
    auto tagged = make_smem_ptr(storage + 0);
    using Tag = decltype(tagged);
    using iter_adaptor = cute::iter_adaptor<typename Tag::iterator, Tag>;
    static_assert(std::is_member_function_pointer_v<decltype(&iter_adaptor::get)>);
    assert(tagged.get() == storage);
    auto mapping = tile_to_shape(GMMA::Layout_K_SW128_Atom<H>{}, make_shape(_8{}, _64{}));
    auto tensor = make_tensor(tagged, mapping);
    auto inner = tensor.data().get();
    assert(inner.get() == storage);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
