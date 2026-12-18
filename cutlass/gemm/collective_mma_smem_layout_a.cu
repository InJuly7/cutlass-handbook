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
    "Hopper 的 SS、RS 及 SM120 块缩放主循环布局为三阶，SM100 单 CTA、双 CTA 的 UMMA 主循环布局为四阶。核对每个 stage 的完整地址映射及互不重叠的存储范围，双 CTA 的 A 和 B 局部 tile 各覆盖全局 tile 的一半。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_mma_tiled_mma",
    "cutlass.gemm.sm100_dense_1sm",
    "cutlass.gemm.sm120_nvf4",
    "cutlass.gemm.kernel_cooperative",
    "cute.layout.rank",
    "cute.layout.cosize",
    "cute.layout.size",
    "cutlass.gemm.sm100_dense_2sm",
    "cute.arch.float_e4m3"
  ],
  "cuda_arch": "sm_120a"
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
using Fp4=cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using Fp4Tile=Shape<_128,_128,_256>;

template<class Arch,class Schedule>
using HalfMainloop=typename G::collective::CollectiveBuilder<
    Arch,cutlass::arch::OpClassTensorOp,H,Row,8,H,Col,8,float,
    HalfTile,Cluster,G::collective::StageCount<3>,Schedule>::CollectiveOp;

using TwoCta=typename G::collective::CollectiveBuilder<
    cutlass::arch::Sm100,cutlass::arch::OpClassTensorOp,H,Row,8,H,Col,8,float,
    Shape<_256,_128,_64>,Shape<_2,_1,_1>,G::collective::StageCount<3>,
    G::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;

using FP8=cutlass::float_e4m3_t;
using RegA=typename G::collective::CollectiveBuilder<
    cutlass::arch::Sm90,cutlass::arch::OpClassTensorOp,FP8,Row,16,FP8,Row,16,float,
    HalfTile,Cluster,G::collective::StageCount<3>,G::KernelTmaWarpSpecialized>::CollectiveOp;

using Fp8Smem=typename G::collective::CollectiveBuilder<
    cutlass::arch::Sm90,cutlass::arch::OpClassTensorOp,FP8,Row,16,FP8,Col,16,float,
    HalfTile,Cluster,G::collective::StageCount<3>,G::KernelTmaWarpSpecialized>::CollectiveOp;

using Fp4Mainloop=typename G::collective::CollectiveBuilder<
    cutlass::arch::Sm120,cutlass::arch::OpClassBlockScaledTensorOp,
    Fp4,Row,32,Fp4,Col,32,float,Fp4Tile,Cluster,
    G::collective::StageCount<2>,G::KernelTmaWarpSpecializedCooperative>::CollectiveOp;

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
    using Blackwell=HalfMainloop<cutlass::arch::Sm100,G::KernelTmaWarpSpecialized1SmSm100>;
    check<Hopper,3,128*64,3>();
    check<Blackwell,4,128*64,3>();
    check<TwoCta,4,128*64,3>();
    check<RegA,3,128*64,3>();
    check<Fp8Smem,3,128*64,3>();
    check<Fp4Mainloop,3,128*256,2>();
}
