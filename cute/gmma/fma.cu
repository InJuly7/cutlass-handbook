/* demo-meta
{
  "id": "cute.gmma.fma",
  "learned": false,
  "title": "fma - 直接提交 WGMMA 寄存器乘加",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "fma": "直接使用两端操作数与累加寄存器调用矩阵乘加指令."
  },
  "knowledge_points": [
    "从 shared operand fragment 取得两个描述符, 直接传给四个独立的累加寄存器引用. ScaleOut::Zero 写出第一次 K=32 乘加, ScaleOut::One 叠加第二次."
  ],
  "prerequisites": [
    "cute.gmma.shared_operands",
    "cute.gmma.warpgroup_fence_operand",
    "cute.arch.scale_out",
    "cute.arch.gmma_descriptor",
    "cute.arch.float_e4m3"
  ],
  "warp_reason": "Hopper WGMMA 由完整的 128 线程 warpgroup 共同发出."
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cutlass/arch/barrier.h>

__global__ void probe() {
    using namespace cute;
    using F = cutlass::float_e4m3_t;
    using Op = GMMA::MMA_64x8x32_F32E4M3E4M3_SS_TN<>;
    auto mma = make_tiled_mma(MMA_Atom<Op>{});
    auto lane = mma.get_slice(threadIdx.x);
    auto la = tile_to_shape(GMMA::Layout_K_SW32_Atom<F>{}, make_shape(_64{}, _32{}));
    auto lb = tile_to_shape(GMMA::Layout_K_SW32_Atom<F>{}, make_shape(_8{}, _32{}));
    alignas(1024) __shared__ F left[2048], right[256];
    auto a = make_tensor(make_smem_ptr(left), la);
    auto b = make_tensor(make_smem_ptr(right), lb);
    for (int i = threadIdx.x; i < 2048; i += 128) a(i) = F(2.f);
    for (int i = threadIdx.x; i < 256; i += 128) b(i) = F(3.f);
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
    auto x = lane.make_fragment_A(lane.partition_A(a));
    auto y = lane.make_fragment_B(lane.partition_B(b));
    uint64_t da = x(0), db = y(0);
    Op::CRegisters acc{7.f, 7.f, 7.f, 7.f};
    for (int step = 0; step < 2; ++step) {
        for (float& v : acc) warpgroup_fence_operand(v);
        warpgroup_arrive();
        Op::fma(da, db, acc[0], acc[1], acc[2], acc[3],
                step == 0 ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        for (float& v : acc) {
            warpgroup_fence_operand(v);
            assert(v == 192.f * (step + 1));
        }
    }
}

int main() {
    probe<<<1, 128>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
