/* demo-meta
{
  "id": "cutlass.reduction.reduce_split_k_device",
  "learned": false,
  "title": "cutlass::reduction::device::ReduceSplitK · 执行跨分区求和并结合 C",
  "standard": "c++17",
  "section": "cutlass/reduction",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reduction::device::ReduceSplitK": "执行跨分区求和并结合 C"
  },
  "knowledge_points": [
    "为三个 Split-K 分区构造独立的行主序工作区。实际运行归约，逐元素核对各分区之和乘 alpha 后加 beta×C。"
  ],
  "prerequisites": [
    "cutlass.gemm.linear_combination",
    "cutlass.layout.matrix_shape",
    "cutlass.reduction.reduce_add_fragments",
    "cutlass.gemm.status",
    "cutlass.reduction.reduce_split_k_kernel"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/reduction/device/reduce_split_k.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/reduction/thread/reduction_operators.h>

using Sum = cutlass::reduction::thread::ReduceAdd<float,float,4>;
using End = cutlass::epilogue::thread::LinearCombination<float,4,float,float>;
using Kernel = cutlass::reduction::kernel::ReduceSplitK<cutlass::MatrixShape<4,128>,End,Sum,2>;

int main() {
    using Op = cutlass::reduction::device::ReduceSplitK<Kernel>;
    using Row = cutlass::layout::RowMajor;
    constexpr int rows=4,cols=32,partitions=3,items=rows*cols;
    float *workspace,*c,*d;
    auto s=cudaMallocManaged(&workspace,partitions*items*sizeof(float));
    assert(s==cudaSuccess);
    s=cudaMallocManaged(&c,items*sizeof(float));
    assert(s==cudaSuccess);
    s=cudaMallocManaged(&d,items*sizeof(float));
    assert(s==cudaSuccess);
    for (int i=0;i<items;++i) {
        c[i]=float(i%5);
        d[i]=-1;
        for (int part=0;part<partitions;++part) workspace[part*items+i]=float(i+part);
    }
    Op::Arguments params({rows,cols},partitions,items,{workspace,Row(cols)},
                         {d,Row(cols)},{c,Row(cols)},{2.f,3.f});
    Op op;
    auto code=op(params);
    assert(code==cutlass::Status::kSuccess);
    s=cudaDeviceSynchronize();
    assert(s==cudaSuccess);
    for (int i=0;i<items;++i) assert(d[i]==2.f*(3*i+3)+3.f*(i%5));
    s=cudaFree(d); assert(s==cudaSuccess);
    s=cudaFree(c); assert(s==cudaSuccess);
    s=cudaFree(workspace); assert(s==cudaSuccess);
}
