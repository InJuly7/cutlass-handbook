/* demo-meta
{
  "id": "cute.gmma.tiled_mma_accumulate",
  "learned": false,
  "title": "TiledMMA::accumulate_ - 控制 WGMMA 是否保留累加片段",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TiledMMA::accumulate_": "控制 WGMMA 是否保留累加片段"
  },
  "knowledge_points": [
    "对相同的 FP16 输入连续执行三次 WGMMA. Zero 覆盖旧累加值产生 96, One 在已有值上累加得到 192, 再用 Zero 得到 96."
  ],
  "prerequisites": [
    "cute.gmma.mma_64x8x16_f32bf16bf16_ss",
    "cute.gmma.tiled_mma_frg_type_a",
    "cute.arch.scale_out",
    "cute.algorithm.fill",
    "cute.gmma.warpgroup_arrive",
    "cute.gmma.warpgroup_commit_batch",
    "cute.gmma.warpgroup_wait",
    "cute.gmma.warpgroup_fence_operand",
    "cute.gmma.shared_operands"
  ],
  "cuda_arch": "sm_90a",
  "warp_reason": "WGMMA 需要四个 warp 共同参与."
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;

__global__ void probe() {
    using H = cutlass::half_t;
    using Op = GMMA::MMA_64x16x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>;
    auto mma = make_tiled_mma(MMA_Atom<Op>{});
    using TiledMMA = decltype(mma);
    static_assert(std::is_same_v<decltype(TiledMMA::accumulate_), GMMA::ScaleOut>);
    auto lane = mma.get_slice(threadIdx.x);
    constexpr auto la = tile_to_shape(GMMA::Layout_K_SW32_Atom<H>{}, make_shape(_64{}, _16{}));
    constexpr auto lb = tile_to_shape(GMMA::Layout_K_SW32_Atom<H>{}, make_shape(_16{}, _16{}));
    alignas(1024) __shared__ H left[cosize(la)];
    alignas(1024) __shared__ H right[cosize(lb)];
    auto a = make_tensor(make_smem_ptr(left), la);
    auto b = make_tensor(make_smem_ptr(right), lb);
    for (int i = threadIdx.x; i < size(a); i += 128) a(i) = H(2);
    for (int i = threadIdx.x; i < size(b); i += 128) b(i) = H(3);
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
    auto x = lane.make_fragment_A(lane.partition_A(a));
    auto y = lane.make_fragment_B(lane.partition_B(b));
    auto acc = lane.partition_fragment_C(make_tensor<float>(make_shape(_64{}, _16{})));
    fill(acc, 7.f);
    for (int step = 0; step < 3; ++step) {
        mma.accumulate_ = step == 1 ? GMMA::ScaleOut::One : GMMA::ScaleOut::Zero;
        warpgroup_fence_operand(acc);
        warpgroup_arrive();
        gemm(mma, x, y, acc);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(acc);
        for (int i = 0; i < size(acc); ++i) assert(acc(i) == (step == 1 ? 192.f : 96.f));
    }
}

int main() {
    probe<<<1, 128>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
