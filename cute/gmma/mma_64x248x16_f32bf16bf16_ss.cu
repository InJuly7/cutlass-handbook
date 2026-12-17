/* demo-meta
{
  "id": "cute.gmma.mma_64x248x16_f32bf16bf16_ss",
  "learned": false,
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "MMA_64x248x16_F32BF16BF16_SS · 64×248×16 BF16 与 FP32 累加",
  "primitives": {
    "MMA_64x248x16_F32BF16BF16_SS": "由一个 warpgroup 执行 64×248×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。"
  },
  "knowledge_points": [
    "A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 124 个 FP32 累加值.",
    "分别检查 K 主序和物理共享布局改为 MN 主序时的输出.",
    "该尺寸由扩展 WGMMA 头文件提供."
  ],
  "prerequisites": [
    "cute.gmma.shared_operands",
    "cute.gmma.warpgroup_fence_operand",
    "cute.tensor.make_identity_tensor",
    "cute.arch.layout_mn_inter_atom"
  ],
  "cuda_arch": "sm_90a",
  "warp_reason": "WGMMA 由四个 warp 共同提供操作数并发出指令."
}
*/
#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
#include "gmma_probe.hpp"

using namespace cute::SM90;
using Operation = GMMA::MMA_64x248x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::K>;

__global__ void probe() {
    handbook::assert_gmma<Operation, true, true>();
    handbook::assert_gmma<GMMA::MMA_64x248x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::MN>, true, false>();
    handbook::assert_gmma<GMMA::MMA_64x248x16_F32BF16BF16_SS<GMMA::Major::MN, GMMA::Major::K>, false, true>();
    handbook::assert_gmma<GMMA::MMA_64x248x16_F32BF16BF16_SS<GMMA::Major::MN, GMMA::Major::MN>, false, false>();
}

int main() {
    probe<<<1, 128>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
