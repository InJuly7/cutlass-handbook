/* demo-meta
{
  "id": "cutlass.epilogue.collective.vectorized_epilogue",
  "learned": false,
  "title": "collective::Epilogue · 构造逐线程向量化尾处理",
  "standard": "c++17",
  "section": "cutlass/epilogue/collective",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "collective::Epilogue": "把逐线程融合算子和共享内存搬运配置组合成 CTA 尾处理"
  },
  "knowledge_points": [
    "用一个 warp 的复制布局实例化尾处理, 检查它可以构造主机参数."
  ],
  "prerequisites": [
    "cutlass.gemm.linear_combination",
    "cutlass.numeric.half_t",
    "cute.atom.copy_atom",
    "cute.atom.tiled_copy_type",
    "cute.atom.default_copy",
    "cute.layout.shape",
    "cute.layout.stride_type"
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
    [[maybe_unused]] Epilogue::Arguments args{};
}
