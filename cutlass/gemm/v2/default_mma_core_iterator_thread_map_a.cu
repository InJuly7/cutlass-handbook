/* demo-meta
{
  "id": "cutlass.gemm.v2.default_mma_core_iterator_thread_map_a",
  "learned": false,
  "title": "DefaultMmaCore::IteratorThreadMapA · 读取 A 操作数的线程映射",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultMmaCore::IteratorThreadMapA": "读取 A 操作数的线程映射"
  },
  "knowledge_points": [
    "两级和三级 FP16 配置的 A 分块在连续方向覆盖 K，在另一方向覆盖 M。检查每次访问的八个元素及 CTA 的向量总数。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_core",
    "cutlass.gemm.v2.default_mma_core_threads",
    "cutlass.gemm.v2.default_mma_core_smem_iterator_a"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma_core_sm75.h>
#include <cutlass/gemm/threadblock/default_mma_core_sm80.h>

using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 64, 64>;
using Warp = cutlass::gemm::GemmShape<64, 32, 32>;
using TuringInstruction = cutlass::gemm::GemmShape<16, 8, 8>;
using AmpereInstruction = cutlass::gemm::GemmShape<16, 8, 16>;

template<class Instruction, int stages>
using Core = cutlass::gemm::threadblock::DefaultMmaCore<
    Block, Warp, Instruction, Half, Row, Half, Col, float, Row,
    cutlass::arch::OpClassTensorOp, stages>;

template<class DefaultMmaCore>
constexpr bool check_map() {
    using Map = typename DefaultMmaCore::IteratorThreadMapA;
    using Iterator = typename DefaultMmaCore::SmemIteratorA;
    using Shape = typename Map::Shape;
    static_assert(std::is_same_v<Map, typename Iterator::ThreadMap>);
    static_assert(Map::kElementsPerAccess == 8);
    static_assert(Shape::kContiguous == Block::kK && Shape::kStrided == Block::kM);
    constexpr int vectors = Shape::kCount / Map::kElementsPerAccess;
    return vectors == DefaultMmaCore::kThreads * Map::Iterations::kCount;
}

int main() {
    static_assert(check_map<Core<TuringInstruction, 2>>());
    static_assert(check_map<Core<AmpereInstruction, 3>>());
}
