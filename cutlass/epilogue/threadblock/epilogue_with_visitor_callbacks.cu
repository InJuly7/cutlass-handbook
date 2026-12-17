/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.epilogue_with_visitor_callbacks",
  "learned": false,
  "title": "EpilogueWithVisitorCallbacks · 将 SM80 输出的 epilogue 数据交换接到回调树",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "EpilogueWithVisitorCallbacks": "将 SM80 输出的 epilogue 数据交换接到回调树"
  },
  "knowledge_points": [
    "复用默认 TensorOp epilogue 的 warp 交换并挂接累加器到辅助输出回调，核对两级缓冲的类型与参数。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_gemm_kernel",
    "cutlass.epilogue.round_style",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.v2.output_tile_thread_layout",
    "cutlass.gemm.sm80",
    "cutlass.gemm.v2.sm80_evt_tree",
    "cute.layout.stride_type",
    "cutlass.gemm.v2.sm80_visitor_acc_fetch",
    "cutlass.gemm.v2.sm80_visitor_aux_store",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cstdint>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>

namespace visits = cutlass::epilogue::threadblock;

using Tile = cutlass::gemm::GemmShape<32, 32, 32>;
using Inst = cutlass::gemm::GemmShape<16, 8, 16>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Half = cutlass::half_t;
using End = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Base = cutlass::gemm::kernel::DefaultGemm<Half, Row, 8, Half, Col, 8, float, Row, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, Tile, Tile, Inst, End, Grid, 3, false,
    cutlass::arch::OpMultiplyAdd>::GemmKernel;

using Mapping = visits::OutputTileThreadLayout<Tile, Tile, float, 4, 2>;
using Striding = cute::Stride<int64_t, cute::_1, int64_t>;
using Store = visits::VisitorAuxStore<Mapping, float, cutlass::FloatRoundStyle::round_to_nearest, Striding>;
using Tree = visits::Sm80EVT<Store, visits::VisitorAccFetch>;

int main() {
    using New = visits::EpilogueWithVisitorCallbacks<Base::Epilogue, Tree, 2>;
    static_assert(New::Pipelined);
    static_assert(std::is_same_v<New::Params, Tree::Params>);
    static_assert(std::is_same_v<New::WarpTileIterator, Base::Epilogue::WarpTileIterator>);
}
