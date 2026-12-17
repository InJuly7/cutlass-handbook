/* demo-meta
{
  "id": "cute.tma.prefetch",
  "learned": false,
  "title": "cute::prefetch · 用复制原子预取 TMA 源数据",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::prefetch": "按 TMA 源分片坐标发出全局数据预取提示, 无需物化共享内存目标."
  },
  "knowledge_points": [
    "仅首 lane 预取有效 tile. 同步后检查源内容, 并通过生成的 PTX 查验数据预取指令."
  ],
  "prerequisites": [
    "cute.tma.tma_partition"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

template<class Load>
__global__ void hint(CUTE_GRID_CONSTANT Load const load) {
    if (threadIdx.x != 0) return;
    alignas(1024) __shared__ float storage[256];
    auto dims = make_shape(_32{}, _8{});
    auto local = tile_to_shape(GMMA::Layout_MN_SW128_Atom<float>{}, dims);
    auto shared = make_tensor(make_smem_ptr(storage), local);
    auto global = load.get_tma_tensor(dims);
    auto [src, dst] = tma_partition(load, group_modes<0, 2>(shared), group_modes<0, 2>(global));
    cute::prefetch(load, src);
}

int main() {
    auto dims = make_shape(_32{}, _8{});
    int ld = 32;
    auto pitch = make_layout(dims, make_stride(_1{}, ld));
    auto local = tile_to_shape(GMMA::Layout_MN_SW128_Atom<float>{}, dims);
    float* storage;
    auto status = cudaMallocManaged(&storage, 256 * sizeof(float));
    assert(status == cudaSuccess);
    storage[0] = 17;
    auto global = make_tensor(make_gmem_ptr(storage), pitch);
    auto load = make_tma_atom(SM90_TMA_LOAD{}, global, local, dims);
    hint<<<1, 32>>>(load);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(storage[0] == 17);
    status = cudaFree(storage);
    assert(status == cudaSuccess);
}
