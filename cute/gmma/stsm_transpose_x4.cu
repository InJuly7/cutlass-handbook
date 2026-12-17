/* demo-meta
{
  "id": "cute.gmma.stsm_transpose_x4",
  "learned": false,
  "title": "SM90_U16x8_STSM_T · 转置写入共享内存",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_U16x8_STSM_T": "一个 warp 每次存储 4 个 8×8 的 16 位矩阵. 每线程提供 4 个打包的 32 位源字."
  },
  "knowledge_points": [
    "同一逻辑元素从寄存器写入转置布局的共享视图. 按物理偏移核对每个值, 同时验证源字数量."
  ],
  "prerequisites": [
    "cute.atom.partition_s",
    "cute.atom.partition_d",
    "cute.algorithm.make_fragment_like",
    "cute.tensor.make_smem_ptr",
    "cute.tensor.make_gmem_ptr",
    "cute.layout.shape_of",
    "cute.arch.s_registers",
    "cute.atom.d_registers",
    "cute.gmma.stsm",
    "cute.gmma.stsm_transpose_x2"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90.hpp>

using namespace cute;

__global__ void verify(uint16_t const* input) {
    using Op = SM90_U16x8_STSM_T;
    static_assert(std::extent_v<Op::SRegisters> == 4);
    static_assert(sizeof(Op::DRegisters) == 16);
    alignas(16) __shared__ uint16_t shared[1024];
    auto dims = make_shape(_32{}, _32{});
    auto global = make_tensor(make_gmem_ptr(input), make_layout(dims, make_stride(_32{}, _1{})));
    auto output = make_tensor(make_smem_ptr(shared), make_layout(dims, make_stride(_32{}, _1{})));
    auto plan = make_tiled_copy(Copy_Atom<Op, uint16_t>{}, make_layout(make_shape(_4{}, _8{})),
                                make_layout(make_shape(_8{}, _1{})));
    auto lane = plan.get_slice(threadIdx.x);
    auto src = lane.partition_S(global);
    auto dst = lane.partition_D(output);
    auto regs = make_fragment_like(src);
    copy(src, regs);
    copy(plan, regs, dst);
    __syncthreads();
    for (int i = threadIdx.x; i < 1024; i += 32)
        assert(shared[i] == i / 32 * 32 + i % 32 + 1);
}

int main() {
    uint16_t* input;
    auto status = cudaMallocManaged(&input, 1024 * sizeof(uint16_t));
    assert(status == cudaSuccess);
    for (int i = 0; i < 1024; ++i) input[i] = i + 1;
    verify<<<1, 32>>>(input);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(input);
    assert(status == cudaSuccess);
}
