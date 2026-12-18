/* demo-meta
{
  "id": "cute.gmma.as_position_independent_swizzle_tensor",
  "learned": false,
  "title": "as_position_independent_swizzle_tensor - 把共享指针的重排移到张量布局",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "as_position_independent_swizzle_tensor": "在满足对齐的共享内存上, 将字节地址重排转换成元素布局重排, 保留对应元素的地址."
  },
  "knowledge_points": [
    "对一块 K 主序 tile 逐项核对转换前后的元素地址和值. 对普通共享视图也核对地址保持."
  ],
  "prerequisites": [
    "cute.tensor.make_smem_ptr",
    "cute.tensor.data",
    "cute.arch.layout_k_sw32_atom",
    "cute.arch.tile_to_shape"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

__global__ void probe() {
    alignas(1024) __shared__ float data[64];
    int lane = threadIdx.x;
    for (int i = lane; i < 64; i += 32) data[i] = i + 1.f;
    __syncthreads();
    auto dims = make_shape(_8{}, _8{});
    auto grid = tile_to_shape(GMMA::Layout_K_SW32_Atom<float>{}, dims);
    auto swizzled = make_tensor(make_smem_ptr(data), grid);
    auto linear = make_tensor(make_smem_ptr(data), make_layout(dims, make_stride(_8{}, _1{})));
    auto view = as_position_independent_swizzle_tensor(swizzled);
    auto same = as_position_independent_swizzle_tensor(linear);
    for (int i = lane; i < 64; i += 32) {
        assert(&view(i) == &swizzled(i) && view(i) == swizzled(i));
        assert(&same(i) == &linear(i));
    }
    if (lane == 0) assert(&view(4, 0) == &linear(4, 4));
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
