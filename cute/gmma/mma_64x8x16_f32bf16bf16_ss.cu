/* demo-meta
{
  "id": "cute.gmma.mma_64x8x16_f32bf16bf16_ss",
  "learned": false,
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "MMA_64x8x32_F32E4M3E4M3_SS_TN - WGMMA 共享内存 A, B设备验证",
  "primitives": {
    "MMA_64x8x32_F32E4M3E4M3_SS_TN": "WGMMA 共享内存 A, B, 通过类型选择 tile 形状及输入和累加格式."
  },
  "knowledge_points": [
    "一个 warpgroup 按 tile 形状分担累加器. 分别用代表性输入格式, 形状和主序执行乘加, 并逐元素检查结果."
  ],
  "prerequisites": [
    "cute.gmma.shared_operands",
    "cute.gmma.warpgroup_fence_operand",
    "cute.arch.layout_mn_inter_atom",
    "cute.atom.mma_traits_shape_mnk",
    "cute.atom.mma_traits_val_type_b",
    "cute.arch.float_e4m3",
    "cute.atom.a_registers",
    "cute.arch.gmma_n8"
  ],
  "cuda_arch": "sm_90a",
  "warp_reason": "WGMMA 由四个 warp 共同提供操作数并发出指令.",
  "continuation_of": "cute.arch.gmma_n8"
}
*/
#include "gmma_probe.hpp"

using namespace cute::SM90;

__global__ void probe() {
    handbook::assert_gmma<GMMA::MMA_64x8x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::K>, true, true>();
    handbook::assert_gmma<GMMA::MMA_64x8x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::MN>, true, false>();
    handbook::assert_gmma<GMMA::MMA_64x16x32_F32E4M3E4M3_SS_TN<>, true, true>();
    handbook::assert_gmma<GMMA::MMA_64x16x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>, true, true>();
    handbook::assert_gmma<GMMA::MMA_64x16x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::MN>, true, false>();
}

int main() {
    probe<<<1, 128>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
