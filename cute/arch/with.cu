/* demo-meta
{
  "id": "cute.arch.with",
  "learned": false,
  "title": "with · 绑定加载完成屏障",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "with": "把加载描述符和完成屏障绑定成可执行的加载对象."
  },
  "knowledge_points": [
    "只在 decltype 中验证返回类型发生变化. 实际执行时必须使用已初始化的共享内存屏障."
  ],
  "prerequisites": [
    "cute.arch.make_tma_copy",
    "cute.arch.transaction_barrier"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

int main() {
    auto shape = make_shape(_32{}, _8{});
    int ld = 32;
    auto layout = make_layout(shape, make_stride(_1{}, ld));
    auto shared = tile_to_shape(GMMA::Layout_MN_SW128_Atom<float>{}, shape);
    float* data;
    auto status = cudaMalloc(&data, 32 * 8 * sizeof(float));
    assert(status == cudaSuccess);
    auto global = make_tensor(make_gmem_ptr(data), layout);
    auto load = make_tma_copy(SM90_TMA_LOAD{}, global, shared, shape, _1{});
    uint64_t barrier = 0;
    using Bound = decltype(load.with(barrier));
    static_assert(!std::is_same_v<Bound, decltype(load)>);
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
