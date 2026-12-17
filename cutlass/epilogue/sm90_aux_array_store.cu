/* demo-meta
{
  "id": "cutlass.epilogue.sm90_aux_array_store",
  "learned": false,
  "title": "Sm90AuxArrayStore · 为指针数组的辅助输出选择存储节点",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90AuxArrayStore": "为指针数组的辅助输出选择存储节点"
  },
  "knowledge_points": [
    "普通批处理给一个共同步长, 分组模式为每组提供独立步长. 核对两种类型的指针数组与步长参数."
  ],
  "prerequisites": [
    "cutlass.epilogue.sm90_aux_store",
    "cute.layout.make_layout",
    "cute.atom.universal_copy"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;
namespace fusion = cutlass::epilogue::fusion;

int main() {
    using Tile = Shape<_32,_32>;
    using Layout = Layout<Shape<_8,_4>, Stride<_1,_8>>;
    using Strides = Stride<_1,int64_t,int64_t>;
    constexpr auto round = cutlass::FloatRoundStyle::round_to_nearest;
    using Batch = fusion::Sm90AuxArrayStore<2,1,Tile,float,round,Strides,Layout,UniversalCopy<float>>;
    using Group = fusion::Sm90AuxArrayStore<2,1,Tile,float,round,Strides*,Layout,UniversalCopy<float>>;
    static_assert(!Batch::IsGroupedGemmKernel && Group::IsGroupedGemmKernel);
    static_assert(std::is_same_v<decltype(Batch::Arguments{}.ptr_aux), float**>);
    static_assert(std::is_same_v<decltype(Group::Arguments{}.dAux), Strides*>);
}
