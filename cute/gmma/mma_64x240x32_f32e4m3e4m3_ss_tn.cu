/* demo-meta
{
  "id": "cute.gmma.mma_64x240x32_f32e4m3e4m3_ss_tn",
  "learned": false,
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "MMA_64x240x32_F32E4M3E4M3_SS_TN · 64×240×32 E4M3 与 FP32 累加",
  "primitives": {
    "MMA_64x240x32_F32E4M3E4M3_SS_TN": "由一个 warpgroup 执行 64×240×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。"
  },
  "knowledge_points": [
    "A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 120 个 FP32 累加值.",
    "该尺寸由扩展 WGMMA 头文件提供."
  ],
  "prerequisites": [
    "cute.gmma.shared_operands",
    "cute.gmma.warpgroup_fence_operand",
    "cute.tensor.make_identity_tensor"
  ],
  "cuda_arch": "sm_90a",
  "warp_reason": "WGMMA 由四个 warp 共同提供操作数并发出指令."
}
*/
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#include "gmma_probe.hpp"

using namespace cute::SM90;
using Operation = GMMA::MMA_64x240x32_F32E4M3E4M3_SS_TN<>;

__global__ void probe() {
    handbook::assert_gmma<Operation, true, true>();
}

int main() {
    probe<<<1, 128>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
