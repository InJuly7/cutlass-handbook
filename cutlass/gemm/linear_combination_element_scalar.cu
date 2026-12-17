/* demo-meta
{
  "id": "cutlass.gemm.linear_combination_element_scalar",
  "learned": false,
  "title": "LinearCombination::ElementScalar · 用输出算子的标量类型绑定分组系数",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombination::ElementScalar": "用输出算子的标量类型绑定分组系数"
  },
  "knowledge_points": [
    "一个 warp 为两组读取不同地址的 alpha，每组核对 16 个结果。"
  ],
  "prerequisites": [
    "cutlass.gemm.linear_combination"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/epilogue/thread/linear_combination.h>

using LinearCombination = cutlass::epilogue::thread::LinearCombination<cutlass::half_t, 1, float, float>;

using Scalar = LinearCombination::ElementScalar;

struct Data {
    Scalar coefficient[2];
    Scalar const* alpha[2];
    float result[32];
};

__global__ void scale_groups(Data* data) {
    int lane = threadIdx.x;
    LinearCombination combine(LinearCombination::Params(data->alpha, nullptr), lane / 16);
    LinearCombination::FragmentAccumulator accumulator{};
    accumulator[0] = 4.f;
    data->result[lane] = float(combine(accumulator)[0]);
}

int main() {
    Data* data = nullptr;
    auto allocated = cudaMallocManaged(&data, sizeof(Data));
    assert(allocated == cudaSuccess);
    data->coefficient[0] = 0.5f;
    data->coefficient[1] = 2.f;
    for (int group = 0; group < 2; ++group) data->alpha[group] = &data->coefficient[group];
    scale_groups<<<1, 32>>>(data);
    auto synchronized = cudaDeviceSynchronize();
    assert(synchronized == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane) assert(data->result[lane] == (lane < 16 ? 2.f : 8.f));
    auto freed = cudaFree(data);
    assert(freed == cudaSuccess);
}
