/* demo-meta
{
  "id": "cutlass.gemm.v2.rank_2k_threadblock_shape",
  "learned": false,
  "title": "Rank2K::ThreadblockShape · 从秩 2K 设备接口取得 CTA 分块",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Rank2K::ThreadblockShape": "转发设备 Rank2K 配置的 M、N、K 分块形状。"
  },
  "knowledge_points": [
    "用 FP64 列主序的 32×32×16 分块验证公开类型，按向上取整计算 129×65 矩阵的 15 个逻辑输出 tile。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.rank_2k"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/rank_2k.h>
#include <cutlass/epilogue/thread/linear_combination.h>

using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm80;
using Math = cutlass::arch::OpClassTensorOp;
using Block = cutlass::gemm::GemmShape<32,32,16>;
using Warp = cutlass::gemm::GemmShape<16,16,16>;
using Inst = cutlass::gemm::GemmShape<8,8,4>;
using End = cutlass::epilogue::thread::LinearCombination<double,1,double,double>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Multiply = cutlass::arch::OpMultiplyAdd;
using Rank2K = cutlass::gemm::device::Rank2K<
    double,Col,double,Col,double,Col,cutlass::FillMode::kLower,double,Math,Arch,Block,Warp,Inst,End,Grid,
    4,1,1,false,Multiply,cutlass::ComplexTransform::kNone,cutlass::ComplexTransform::kNone,cutlass::BlasMode::kSymmetric>;
int main() {
    static_assert(std::is_same_v<typename Rank2K::ThreadblockShape, Block>);
    using Tile = typename Rank2K::ThreadblockShape;
    constexpr int m = 129, n = 65;
    constexpr int tiles = ((m + Tile::kM - 1) / Tile::kM) * ((n + Tile::kN - 1) / Tile::kN);
    static_assert(tiles == 15);
}
