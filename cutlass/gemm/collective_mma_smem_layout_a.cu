/* demo-meta
{
  "id": "cutlass.gemm.collective_mma_smem_layout_a",
  "learned": false,
  "title": "CollectiveMma::SmemLayoutA · 读取主循环的A共享内存布局",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "CollectiveMma::SmemLayoutA": "公开 A 输入的共享内存布局，包括 CTA tile 的逻辑坐标、swizzle 及流水线级。"
  },
  "knowledge_points": [
    "Hopper SS、RS 主循环的共享内存布局为三阶。核对每个 stage 的完整地址映射及互不重叠的存储范围。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_mma_tiled_mma",
    "cutlass.gemm.kernel_cooperative",
    "cute.layout.rank",
    "cute.layout.cosize",
    "cute.layout.size",
    "cute.arch.float_e4m3",
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.half_t",
    "cutlass.numeric.float_e2m1_t",
    "cutlass.numeric.nv_float4_t",
    "cutlass.gemm.tensor_op"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <vector>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
namespace G=cutlass::gemm;
using H=cutlass::half_t;
using Row=cutlass::layout::RowMajor;
using Col=cutlass::layout::ColumnMajor;
using Cluster=Shape<_1,_1,_1>;
using HalfTile=Shape<_128,_64,_64>;

template<class Arch,class Schedule>
using HalfMainloop=typename G::collective::CollectiveBuilder<
    Arch,cutlass::arch::OpClassTensorOp,H,Row,8,H,Col,8,float,
    HalfTile,Cluster,G::collective::StageCount<3>,Schedule>::CollectiveOp;

using FP8=cutlass::float_e4m3_t;
using RegA=typename G::collective::CollectiveBuilder<
    cutlass::arch::Sm90,cutlass::arch::OpClassTensorOp,FP8,Row,16,FP8,Row,16,float,
    HalfTile,Cluster,G::collective::StageCount<3>,G::KernelTmaWarpSpecialized>::CollectiveOp;

using Fp8Smem=typename G::collective::CollectiveBuilder<
    cutlass::arch::Sm90,cutlass::arch::OpClassTensorOp,FP8,Row,16,FP8,Col,16,float,
    HalfTile,Cluster,G::collective::StageCount<3>,G::KernelTmaWarpSpecialized>::CollectiveOp;

template<class CollectiveMma,int Rank,int PerStage,int StagesCount>
void check() {
    using Smem=typename CollectiveMma::SmemLayoutA;
    constexpr Smem layout{};
    static_assert(rank(layout)==Rank);
    static_assert(size<Rank-1>(layout)==StagesCount);
    static_assert(size(layout)==PerStage*StagesCount);
    std::vector<bool> visited(int(cosize(layout)),false);
    for (int stage=0;stage<StagesCount;++stage) {
        for (int i=0;i<PerStage;++i) {
            const int offset=layout(i+stage*PerStage);
            assert(offset>=0 && offset<int(visited.size()));
            assert(!visited[offset]);
            visited[offset]=true;
            assert(offset==layout(i)+stage*PerStage);
        }
    }
}

int main() {
    using Hopper=HalfMainloop<cutlass::arch::Sm90,G::KernelTmaWarpSpecialized>;
    check<Hopper,3,128*64,3>();
    check<RegA,3,128*64,3>();
    check<Fp8Smem,3,128*64,3>();
}
