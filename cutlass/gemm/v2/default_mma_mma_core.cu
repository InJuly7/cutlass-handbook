/* demo-meta
{
  "id": "cutlass.gemm.v2.default_mma_mma_core",
  "learned": false,
  "title": "DefaultMma::MmaCore · 取得设备流水线的经典 MMA 配置",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultMma::MmaCore": "取得设备流水线的经典 MMA 配置"
  },
  "knowledge_points": [
    "对比 16 字节和 8 字节的 A 访问，核对公开的 DefaultMmaCore 分别使用 Global 和 Always 缓存策略。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma",
    "cute.arch.cache_operation"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma.h>

using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 64, 64>;
using Warp = cutlass::gemm::GemmShape<64, 32, 32>;
using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
using OpClass = cutlass::arch::OpClassTensorOp;
using Math = cutlass::arch::OpMultiplyAdd;
using CacheOperation = cutlass::arch::CacheOperation;

template<int align_a>
using Config = cutlass::gemm::threadblock::DefaultMma<
    Half, Row, align_a, Half, Col, 8, float, Row, OpClass,
    cutlass::arch::Sm80, Block, Warp, Instruction, 3, Math>;

template<class DefaultMma, CacheOperation::Kind cache_a>
constexpr bool core_matches() {
    using Expected = cutlass::gemm::threadblock::DefaultMmaCore<
        Block, Warp, Instruction, Half, Row, Half, Col, float, Row, OpClass, 3, Math, false,
        cache_a, CacheOperation::Global>;
    return std::is_same_v<typename DefaultMma::MmaCore, Expected>;
}

int main() {
    static_assert(core_matches<Config<8>, CacheOperation::Global>());
    static_assert(core_matches<Config<4>, CacheOperation::Always>());
}
