/* demo-meta
{
  "id": "cutlass.layout.fast_divmod",
  "learned": false,
  "title": "FastDivmod - 把线性编号拆成商和余数",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "FastDivmod": "为固定正除数预计算参数, 之后可重复使用同一个对象求商和余数."
  },
  "knowledge_points": [
    "主机构造固定除数 5 的对象; 32 个 GPU 线程把编号拆为商和余数."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/fast_math.h>

using namespace cute;

__global__ void probe(cutlass::FastDivmod split) {
    {
        int i = threadIdx.x;
        int q, r;
        split(q, r, i);
        assert(q == i / 5 && r == i % 5);
    }
}

int main() {
    cutlass::FastDivmod split(5);
    probe<<<1, 32>>>(split);
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
