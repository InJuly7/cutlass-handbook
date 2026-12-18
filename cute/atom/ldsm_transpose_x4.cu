/* demo-meta
{
  "id": "cute.atom.ldsm_transpose_x4",
  "learned": false,
  "title": "SM75_U16x8_LDSM_T - 按转置映射读取四块共享矩阵",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM75_U16x8_LDSM_T": "一个 warp 从共享内存加载四个 8x8 的 16 位矩阵, 转置 lane 和寄存器值之间的对应关系."
  },
  "knowledge_points": [
    "给共享矩阵填入与行列有关的值. 通过寄存器分片写入另一种物理布局, 逐项检查逻辑坐标保持."
  ],
  "prerequisites": [
    "cute.atom.ldsm",
    "cute.atom.partition_s",
    "cute.atom.partition_d",
    "cute.algorithm.make_fragment_like",
    "cute.tensor.make_smem_ptr",
    "cute.tensor.make_gmem_ptr"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm75.hpp>

using namespace cute;

__global__ void transfer(uint16_t* output) {
    alignas(16) __shared__ uint16_t storage[1024];
    auto dims = make_shape(_32{}, _32{});
    auto row = make_layout(dims, make_stride(_32{}, _1{}));
    auto col = make_layout(dims, make_stride(_1{}, _32{}));
    auto input = make_tensor(make_smem_ptr(storage), row);
    auto target = make_tensor(make_gmem_ptr(output), col);
    for (int i = threadIdx.x; i < 1024; i += 32) storage[i] = i + 1;
    __syncthreads();

    auto plan = make_tiled_copy(Copy_Atom<SM75_U16x8_LDSM_T, uint16_t>{},
                                make_layout(make_shape(_4{}, _8{})),
                                make_layout(make_shape(_8{}, _1{})));
    auto lane = plan.get_slice(threadIdx.x);
    auto src = lane.partition_S(input);
    auto dst = lane.partition_D(target);
    auto regs = make_fragment_like(dst);
    copy(plan, src, regs);
    copy(regs, dst);
}

int main() {
    uint16_t* output;
    auto status = cudaMallocManaged(&output, 1024 * sizeof(uint16_t));
    assert(status == cudaSuccess);
    transfer<<<1, 32>>>(output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int row = 0; row < 32; ++row)
        for (int col = 0; col < 32; ++col)
            assert(output[row + 32*col] == 32*row + col + 1);
    status = cudaFree(output);
    assert(status == cudaSuccess);
}
