/* demo-meta
{
  "id": "cutlass.epilogue.scalar_reduction",
  "learned": false,
  "title": "Sm90ScalarReduction · 把多行多列归约到一个标量",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90ScalarReduction": "分别指定寄存器内归约和写到全局内存的原子操作, 参数提供目标地址与归约单位元."
  },
  "knowledge_points": [
    "所有行列使用同一个输出地址. 加法的单位元是 0. 这里只检查参数, 不启动归约内核."
  ],
  "prerequisites": [
    "cutlass.epilogue.plus",
    "cutlass.epilogue.atomic_add",
    "cutlass.epilogue.round_style",
    "cute.layout.stride_type",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;

using namespace cutlass::epilogue::fusion;

int main() {
    using Reduce = Sm90ScalarReduction<cutlass::plus, cutlass::atomic_add, float, float,
                                       cutlass::FloatRoundStyle::round_to_nearest, Stride<_0,_0,_0>>;
    float result = 0;
    Reduce::Arguments args{&result, 0.f, {}};
    auto grid = make_layout(make_shape(4, 3, 1), args.dScalar);
    assert(grid(3, 2, 0) == 0);
    assert(args.ptr_scalar == &result && args.reduction_identity == 0.f);
}
