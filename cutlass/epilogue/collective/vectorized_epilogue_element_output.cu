/* demo-meta
{
  "id": "cutlass.epilogue.collective.vectorized_epilogue_element_output",
  "learned": false,
  "title": "Epilogue::ElementOutput · 取得向量化尾处理的输出类型",
  "standard": "c++17",
  "section": "cutlass/epilogue/collective",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Epilogue::ElementOutput": "公开逐线程算子的输出类型"
  },
  "knowledge_points": [
    "用 half 输出、float 累加和 double 计算的线程算子, 验证向量化尾处理转发正确的类型."
  ],
  "prerequisites": [
    "cutlass.epilogue.collective.vectorized_epilogue"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/thread/linear_combination.h>

using namespace cute;
using OutputOp = cutlass::epilogue::thread::LinearCombination<cutlass::half_t, 1, float, double>;
using StrideCD = Stride<_1, _64, _0>;
using SmemLayout = Layout<Shape<_32, _8>>;
using CopyAtom = Copy_Atom<DefaultCopy, float>;
using ReadCopy = TiledCopy<CopyAtom, Layout<Shape<_32, _1>>, Shape<_32, _1>>;
using Epilogue = cutlass::epilogue::collective::Epilogue<
    StrideCD, StrideCD, OutputOp, SmemLayout, CopyAtom, ReadCopy, CopyAtom>;

int main() {
    static_assert(std::is_same_v<Epilogue::ElementOutput, cutlass::half_t>);
}
