/* demo-meta
{
  "id": "cutlass.gemm.v2.linear_combination_residual_block",
  "learned": false,
  "title": "LinearCombinationResidualBlock · 在尾处理中合并 bias 与两路残差",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombinationResidualBlock": "在尾处理中合并 bias 与两路残差"
  },
  "knowledge_points": [
    "不引入非线性激活，用不同的 alpha 和 beta 核对累加器、bias 和两路残差的贡献。"
  ],
  "prerequisites": [
    "cutlass.numeric.identity_activation",
    "cutlass.epilogue.plus"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/epilogue/thread/activation.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/linear_combination_residual_block.h>

using Residual = cutlass::epilogue::thread::LinearCombinationResidualBlock<
    float,float,float,float,4,cutlass::epilogue::thread::Identity,cutlass::plus,
    cutlass::epilogue::thread::Identity,cutlass::plus>;
int main() {
    Residual op({2.f,3.f});
    Residual::FragmentOutput result{},aux{};
    Residual::FragmentAccumulator accumulator{1.f,2.f,3.f,4.f};
    Residual::FragmentC source1{0.f,1.f,2.f,3.f},source2{2.f,2.f,2.f,2.f};
    Residual::FragmentCompute bias{1.f,1.f,1.f,1.f};
    op(result,aux,accumulator,source1,source2,bias);
    for (int i=0;i<4;++i) assert(result[i]==float(2*(i+1)+1+3*(i+2)));
}
