/* demo-meta
{
  "id": "cute.gmma.mma_64x256x16_f32f16f16_rs",
  "learned": false,
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "title": "MMA_64x256x16_F32F16F16_RS · 64×256×16 FP16 与 FP32 累加",
  "primitives": {
    "MMA_64x256x16_F32F16F16_RS": "由一个 warpgroup 执行 64×256×16 FP16 与 FP32 累加。A 取自寄存器，B 取自共享内存。"
  },
  "knowledge_points": [
    "A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 128 个 FP32 累加值.",
    "分别检查 K 主序和物理共享布局改为 MN 主序时的输出."
  ],
  "prerequisites": [
    "cute.gmma.shared_operands",
    "cute.gmma.warpgroup_fence_operand",
    "cute.tensor.make_identity_tensor",
    "cute.atom.partition_fragment_a",
    "cute.arch.layout_mn_inter_atom"
  ],
  "cuda_arch": "sm_90a",
  "warp_reason": "WGMMA 由四个 warp 共同提供操作数并发出指令."
}
*/
#include "gmma_probe.hpp"

using namespace cute::SM90;
using Operation = GMMA::MMA_64x256x16_F32F16F16_RS<GMMA::Major::K, GMMA::Major::K>;

__global__ void probe() {
    handbook::assert_gmma<Operation, true, true>();
    handbook::assert_gmma<GMMA::MMA_64x256x16_F32F16F16_RS<GMMA::Major::K, GMMA::Major::MN>, true, false>();
}

int main() {
    probe<<<1, 128>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
