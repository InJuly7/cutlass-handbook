/* demo-meta
{
  "id": "cute.tma.multicast",
  "learned": false,
  "title": "SM90_TMA_LOAD_MULTICAST · 构造多播加载计划",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_TMA_LOAD_MULTICAST": "让一次 TMA 加载可以向同一集群内多个线程块发送数据. 计划还需指定参与者数量."
  },
  "knowledge_points": [
    "同一布局下, 参与者数量由 1 变为 2. 这里只验证描述符构造与逻辑参与者数量."
  ],
  "prerequisites": [
    "cute.arch.make_tma_copy"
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
    auto single = make_tma_copy(SM90_TMA_LOAD{}, x, shared, dims, _1{});
    auto pair = make_tma_copy(SM90_TMA_LOAD_MULTICAST{}, x, shared, dims, _2{});
    static_assert(size(single) == 1 && size(pair) == 2);
    status = cudaFree(src);
    assert(status == cudaSuccess);
}
