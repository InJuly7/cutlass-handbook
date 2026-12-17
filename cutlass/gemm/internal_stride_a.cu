/* demo-meta
{
  "id": "cutlass.gemm.internal_stride_a",
  "learned": false,
  "title": "InternalStrideA · 取得分组 GEMM 单组的 A 步长类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "InternalStrideA": "取得分组 GEMM 单组的 A 步长类型"
  },
  "knowledge_points": [
    "A 外部步长参数的类型带指针。验证 Kernel 去掉一层指针后得到一条独立的三轴步长记录。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.epilogue_tile",
    "cutlass.gemm.group_problem_shape",
    "cutlass.gemm.kernel_ptr_array_cooperative",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.ptr_array_tma_warp_specialized_cooperative",
    "cute.layout.shape",
    "cutlass.gemm.sm90",
    "cutlass.gemm.stage_count",
    "cutlass.numeric.half_t",
    "cutlass.gemm.kernel_universal",
    "cute.layout.rank"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;

int main() {
    using Arch = cutlass::arch::Sm90;
    using Op = cutlass::arch::OpClassTensorOp;
    using H = cutlass::half_t;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using TileMNK = Shape<_128,_128,_64>;
    using Cluster = Shape<_1,_1,_1>;
    namespace E = cutlass::epilogue::collective;
    namespace G = cutlass::gemm::collective;
    using End = E::CollectiveBuilder<Arch,Op,TileMNK,Cluster,E::EpilogueTileAuto,
        float,float,H,Col*,8,H,Col*,8,cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative>::CollectiveOp;
    using Stages = G::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
    using Main = G::CollectiveBuilder<Arch,Op,H,Row*,8,H,Col*,8,float,TileMNK,Cluster,
        Stages,cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative>::CollectiveOp;
    using Problem = cutlass::gemm::GroupProblemShape<Shape<int,int,int>>;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Problem,Main,End>;
    using External = typename Kernel::StrideA;
    using Internal = typename Kernel::InternalStrideA;
    static_assert(std::is_pointer_v<External>);
    static_assert(std::is_same_v<Internal,std::remove_pointer_t<External>>);
    static_assert(rank(Internal{})==3);
}
