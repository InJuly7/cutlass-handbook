/* demo-meta
{
  "id": "cute.gmma.shared_operands",
  "learned": false,
  "title": "组合 · 让整个 warpgroup 检查同一个内积",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "共享内存中的两个 64×16 输入分别填 2 和 3. 每个线程等待提交组结束后核对自己的 32 个累加值均为 96."
  ],
  "prerequisites": [
    "cute.arch.gmma_n8",
    "cute.gmma.make_fragment_a",
    "cute.gmma.make_fragment_b",
    "cute.gmma.warpgroup_wait",
    "cute.arch.tile_to_shape",
    "cute.arch.layout_k_sw32_atom",
    "cute.arch.fence_view_async_shared",
    "cute.tensor.make_smem_ptr",
    "cute.atom.partition_fragment_c",
    "cute.algorithm.gemm",
    "cute.algorithm.clear",
    "cute.gmma.major",
    "cute.atom.c_registers",
    "cutlass.pipeline.warpgroup_size"
  ],
  "warp_reason": "WGMMA 的协作单位是完整的 128 线程 warpgroup."
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cutlass/arch/barrier.h>

using namespace cute;

__global__ void probe() {
    using H = cutlass::half_t;
    using Op = SM90_64x64x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>;
    auto mma = make_tiled_mma(MMA_Atom<Op>{});
    auto lane = mma.get_slice(threadIdx.x);
    auto grid = tile_to_shape(GMMA::Layout_K_SW32_Atom<H>{}, make_shape(_64{}, _16{}));
    alignas(1024) __shared__ H left[1024];
    alignas(1024) __shared__ H right[1024];
    auto a = make_tensor(make_smem_ptr(left), grid);
    auto b = make_tensor(make_smem_ptr(right), grid);
    for (int i = threadIdx.x; i < 1024; i += 128) {
        a(i) = H(2);
        b(i) = H(3);
    }
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
    auto x = lane.make_fragment_A(lane.partition_A(a));
    auto y = lane.make_fragment_B(lane.partition_B(b));
    auto c = make_tensor<float>(make_shape(_64{}, _64{}));
    auto acc = lane.partition_fragment_C(c);
    clear(acc);
    warpgroup_arrive();
    gemm(mma, x, y, acc);
    warpgroup_commit_batch();
    warpgroup_wait<0>();
    static_assert(size(acc) == 32);
    for (int i = 0; i < size(acc); ++i) assert(acc(i) == 96.f);
}

int main() {
    probe<<<1, 128>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
