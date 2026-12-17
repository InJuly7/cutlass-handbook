/* demo-meta
{
  "id": "cutlass.gemm.v2.sm80_evt_tree",
  "learned": false,
  "title": "Sm80EVT · 将累加器读取接到辅助输出节点",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm80EVT": "将累加器读取接到辅助输出节点"
  },
  "knowledge_points": [
    "用一个叶节点和一个根节点构成 SM80 尾处理树，实例化用于设备参数封送的 Arguments。",
    "在编译期核对 Sm80EVT 与 TreeVisitor2x 指向同一模板。Flux 用后者的模板实参提取树节点。"
  ],
  "prerequisites": [
    "cutlass.epilogue.round_style",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.v2.output_tile_thread_layout",
    "cutlass.gemm.sm80",
    "cute.layout.stride_type",
    "cutlass.gemm.v2.sm80_visitor_acc_fetch",
    "cutlass.gemm.v2.sm80_visitor_aux_store",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/threadblock/fusion/visitor_2x.hpp>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/epilogue/thread/linear_combination.h>

using Block = cutlass::gemm::GemmShape<128,128,32>;
using Warp = cutlass::gemm::GemmShape<64,64,32>;
namespace visits = cutlass::epilogue::threadblock;
using ThreadMap = visits::OutputTileThreadLayout<Block,Warp,float,4,1>;
using Striding = cute::Stride<int64_t,cute::_1,int64_t>;
using Store = visits::VisitorAuxStore<ThreadMap,float,cutlass::FloatRoundStyle::round_to_nearest,Striding>;
using Output = visits::Sm80EVT<Store,visits::VisitorAccFetch>;
int main() {
    using Implementation = visits::TreeVisitor2x<Store, visits::VisitorAccFetch>;
    static_assert(std::is_same_v<Output, Implementation>);
    static_assert(sizeof(typename Output::Arguments)>0);
}
