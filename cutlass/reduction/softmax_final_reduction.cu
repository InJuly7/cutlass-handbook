/* demo-meta
{
  "id": "cutlass.reduction.softmax_final_reduction",
  "learned": false,
  "title": "ApplySoftmaxFinalReduction · 合并每行 tile 的最大值和指数和",
  "standard": "c++17",
  "section": "cutlass/reduction",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ApplySoftmaxFinalReduction": "合并每行 tile 的最大值和指数和"
  },
  "knowledge_points": [
    "一个 warp 归约 32 行、每行两个 tile 的统计值。比较全局最大值和重新定标后的指数和倒数。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/arch/memory.h>
#include <cutlass/constants.h>
#include <cutlass/gemm/gemm.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/reduction/kernel/reduce_softmax_final.h>

using Reduction = cutlass::reduction::kernel::ApplySoftmaxFinalReduction<float,float,float,
    cutlass::gemm::GemmShape<32,16,8>>;
__global__ void apply(Reduction::Params params) {
    __shared__ Reduction::SharedStorage shared;
    Reduction{}(params,shared);
}

int main() {
    float *maxima,*sums;
    auto code=cudaMallocManaged(&maxima,64*sizeof(float));
    assert(code==cudaSuccess);
    code=cudaMallocManaged(&sums,64*sizeof(float));
    assert(code==cudaSuccess);
    for (int i=0;i<32;++i) {
        maxima[i]=float(i);
        maxima[i+32]=float(i+1);
        sums[i]=2.f;
        sums[i+32]=3.f;
    }
    Reduction::Params params(Reduction::Arguments({32,32,1},maxima,sums));
    apply<<<1,32>>>(params);
    code=cudaDeviceSynchronize();
    assert(code==cudaSuccess);
    for (int i=0;i<32;++i) {
        assert(maxima[i]==float(i+1));
        assert(std::abs(sums[i]-1.f/(2.f*std::exp(-1.f)+3.f))<0.000002f);
    }
    code=cudaFree(sums); assert(code==cudaSuccess);
    code=cudaFree(maxima); assert(code==cudaSuccess);
}
