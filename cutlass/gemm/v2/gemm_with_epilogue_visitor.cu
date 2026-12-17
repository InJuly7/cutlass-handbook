/* demo-meta
{
  "id": "cutlass.gemm.v2.gemm_with_epilogue_visitor",
  "learned": false,
  "title": "GemmWithEpilogueVisitor · 将主循环、visitor 尾处理和调度接成内核",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmWithEpilogueVisitor": "将主循环、visitor 尾处理和调度接成内核"
  },
  "knowledge_points": [
    "分别传入主循环、尾处理树所在的 epilogue 和网格调度，验证生成类型与构建器默认选择的内核基类一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_gemm_with_visitor"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm_universal.h>

using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm80;
using Math = cutlass::arch::OpClassTensorOp;
using Block = cutlass::gemm::GemmShape<128,128,32>;
using Warp = cutlass::gemm::GemmShape<64,64,32>;
using Inst = cutlass::gemm::GemmShape<16,8,16>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Multiply = cutlass::arch::OpMultiplyAdd;
namespace visits = cutlass::epilogue::threadblock;
using ThreadMap = visits::OutputTileThreadLayout<Block,Warp,float,4,1>;
using Striding = cute::Stride<int64_t,cute::_1,int64_t>;
using Store = visits::VisitorAuxStore<ThreadMap,float,cutlass::FloatRoundStyle::round_to_nearest,Striding>;
using Output = visits::Sm80EVT<Store,visits::VisitorAccFetch>;
int main() {
    using Op = cutlass::gemm::kernel::DefaultGemmWithVisitor<
        H,Row,cutlass::ComplexTransform::kNone,8,H,Col,cutlass::ComplexTransform::kNone,8,
        float,Row,4,float,float,Math,Arch,Block,Warp,Inst,Output,Grid,3,Multiply>;
    using Kernel = typename Op::GemmKernel;
    using VisitorKernel = cutlass::gemm::kernel::GemmWithEpilogueVisitor<
        typename Kernel::Mma,typename Kernel::Epilogue,Grid>;
    static_assert(std::is_base_of_v<VisitorKernel,Kernel>);
    static_assert(sizeof(typename Kernel::Arguments)>0);
}
