/* demo-meta
{
  "id": "cutlass.gemm.v2.sm80_visitor_aux_store",
  "learned": false,
  "title": "VisitorAuxStore · 给旧版尾处理树指定外部输出和步长",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "VisitorAuxStore": "给旧版尾处理树指定外部输出和步长"
  },
  "knowledge_points": [
    "配置 FP32 辅助输出与三轴步长，验证默认指针为空以及每向量四个元素。"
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
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/epilogue/thread/linear_combination.h>

using Block = cutlass::gemm::GemmShape<128,128,32>;
using Warp = cutlass::gemm::GemmShape<64,64,32>;
namespace visits = cutlass::epilogue::threadblock;
using ThreadMap = visits::OutputTileThreadLayout<Block,Warp,float,4,1>;
using Striding = cute::Stride<int64_t,cute::_1,int64_t>;
using Store = visits::VisitorAuxStore<ThreadMap,float,cutlass::FloatRoundStyle::round_to_nearest,Striding>;
int main() {
    Store::Arguments args{};
    assert(args.ptr_aux==nullptr);
    static_assert(Store::VecLength==4);
}
