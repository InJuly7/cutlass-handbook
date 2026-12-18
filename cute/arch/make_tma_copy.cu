/* demo-meta
{
  "id": "cute.arch.make_tma_copy",
  "learned": false,
  "title": "make_tma_copy - 用两种布局构造传输计划",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_tma_copy": "绑定全局张量和共享布局以构造 TMA 搬运对象"
  },
  "knowledge_points": [
    "末参数 1 表示单播, 读写计划各有一个逻辑参与者. 构造描述符不发起复制."
  ],
  "prerequisites": [
    "cute.arch.sm90_tma_load",
    "cute.arch.sm90_tma_store",
    "cute.arch.tile_to_shape",
    "cute.arch.layout_mn_sw128",
    "cute.tensor.make_tensor",
    "cute.tensor.make_gmem_ptr"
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
    auto store = make_tma_copy(SM90_TMA_STORE{}, global, shared, shape, _1{});
    static_assert(size(load) == 1 && size(store) == 1);
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
