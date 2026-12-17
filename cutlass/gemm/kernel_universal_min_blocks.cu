/* demo-meta
{
  "id": "cutlass.gemm.kernel_universal_min_blocks",
  "learned": false,
  "title": "GemmUniversal::MinBlocksPerMultiprocessor · 读取分组 GEMM 的 launch bounds 最小驻留参数",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversal::MinBlocksPerMultiprocessor": "读取分组 GEMM 的 launch bounds 最小驻留参数"
  },
  "knowledge_points": [
    "核对 SM90 FP8 指针数组分组 GEMM 传给 CUDA launch bounds 的每 SM 最少线程块数为 1。"
  ],
  "prerequisites": [
    "cutlass.gemm.kernel_universal",
    "cutlass.gemm.sm90_ptr_array_dispatch",
    "cutlass.epilogue.sm90_ptr_array_tma_dispatch",
    "cutlass.gemm.group_problem_shape",
    "cutlass.gemm.kernel_ptr_array_fp8_fast_accum",
    "cutlass.gemm.ptr_array_tma_warp_specialized_cooperative",
    "cute.arch.float_e4m3"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>

using namespace cute;
namespace epilogue = cutlass::epilogue;
using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
using Fp8 = cutlass::float_e4m3_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _128, _128>;
using Cluster = Shape<_1, _2, _1>;
using End = epilogue::collective::CollectiveBuilder<Arch, Op, TileShape, Cluster,
    epilogue::collective::EpilogueTileAuto, float, float, Fp8, Row*, 16, Fp8, Row*, 16,
    epilogue::PtrArrayTmaWarpSpecializedCooperative>::CollectiveOp;
using Main = cutlass::gemm::collective::CollectiveBuilder<Arch, Op, Fp8, Row*, 16, Fp8, Column*, 16,
    float, TileShape, Cluster, cutlass::gemm::collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperativeFP8FastAccum>::CollectiveOp;
using Problem = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
using GemmUniversal = cutlass::gemm::kernel::GemmUniversal<Problem, Main, End>;

int main() {
    static_assert(GemmUniversal::MinBlocksPerMultiprocessor == 1);
}
