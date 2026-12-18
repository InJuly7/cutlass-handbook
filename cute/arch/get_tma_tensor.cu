/* demo-meta
{
  "id": "cute.arch.get_tma_tensor",
  "learned": false,
  "title": "get_tma_tensor - 按全局形状生成坐标视图",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "get_tma_tensor": "返回用来指定搬运位置的坐标张量"
  },
  "knowledge_points": [
    "把 32x8 TMA 坐标张量传到设备, 实际 lane 访问不同坐标并核对逻辑位置, 而不读取全局内存中的 float."
  ],
  "prerequisites": [
    "cute.arch.make_tma_copy",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

template<class Load>
__global__ void probe(CUTE_GRID_CONSTANT Load const load) {
    auto shape = make_shape(_32{}, _8{});
    auto coords = load.get_tma_tensor(shape);
    static_assert(size<0>(coords) == 32 && size<1>(coords) == 8);
    int lane = threadIdx.x;
    auto coord = coords(lane, 3);
    assert(get<0>(coord) == lane && get<1>(coord) == 3);
}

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
    probe<<<1, 32>>>(load);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
