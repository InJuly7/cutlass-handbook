/* demo-meta
{
  "id": "cute.tma.prefetch_tma_descriptor",
  "learned": false,
  "title": "prefetch_tma_descriptor - 预取描述符",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "prefetch_tma_descriptor": "给设备提示后续会使用这个描述符. 预取不会发起张量传输."
  },
  "knowledge_points": [
    "仅线程 0 发出提示. 核对输入数据仍为原值, 不用它推断缓存命中率."
  ],
  "prerequisites": [
    "cute.tma.get_tma_descriptor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

template<class Load>
__global__ void probe(CUTE_GRID_CONSTANT Load const load, float* src) {
    if (threadIdx.x == 0) prefetch_tma_descriptor(load.get_tma_descriptor());
}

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
    src[0] = 17;
    probe<<<1, 32>>>(load, src);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(src[0] == 17);
    status = cudaFree(src);
    assert(status == cudaSuccess);
}
