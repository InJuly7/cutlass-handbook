/* demo-meta
{
  "id": "cutlass.gemm.v2.kernel_gemm_thread_count",
  "learned": false,
  "title": "Gemm::kThreadCount · 读取经典 GEMM 的 CTA 启动线程数",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Gemm::kThreadCount": "读取内核启动时每个 CTA 的线程数"
  },
  "knowledge_points": [
    "保持 warp tile 为 64×64。把 CTA tile 从 64×64 扩到 128×128，核对公开的启动线程数从 32 变为 128。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_gemm_kernel"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cmath>
#include <cstdint>
#include <cute/tensor.hpp>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm80;
using Math = cutlass::arch::OpClassTensorOp;
using Block = cutlass::gemm::GemmShape<128,128,32>;
using Warp = cutlass::gemm::GemmShape<64,64,32>;
using Inst = cutlass::gemm::GemmShape<16,8,16>;
using End = cutlass::epilogue::thread::LinearCombination<float,4,float,float>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Multiply = cutlass::arch::OpMultiplyAdd;
template <class Tile>
using Kernel = typename cutlass::gemm::kernel::DefaultGemm<
    H, Row, 8, H, Col, 8, float, Row, float, Math, Arch, Tile, Warp, Inst, End, Grid,
    3, false, Multiply>::GemmKernel;

int main() {
    using Gemm = Kernel<Block>;
    using OneWarpGemm = Kernel<Warp>;
    static_assert(Gemm::kThreadCount == 128);
    static_assert(OneWarpGemm::kThreadCount == 32);
}
