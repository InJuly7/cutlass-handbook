/* demo-meta
{
  "id": "cutlass.epilogue.row_broadcast",
  "learned": false,
  "title": "Sm90RowBroadcast · 沿 M 轴复用同一行参数",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90RowBroadcast": "每列读取 N 对应的参数, 可通过指针为空时的默认标量处理缺省输入."
  },
  "knowledge_points": [
    "由默认 stride 构造参数视图. 核对跨行取同一元素、跨列取不同值, 以及默认为零时节点标记为零."
  ],
  "prerequisites": [
    "cutlass.epilogue.col_broadcast",
    "cutlass.epilogue.underlying",
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;
using Bias = cutlass::epilogue::fusion::Sm90RowBroadcast<0, Shape<_64,_64,_32>, float>;

__global__ void verify(float const* bias) {
    __shared__ Bias::SharedStorage storage;
    int col = threadIdx.x;
    auto dims = make_shape(_4{}, _32{}, _1{});
    Bias::Arguments args{bias, 9.f, {}};
    auto params = Bias::to_underlying_arguments(dims, args, nullptr);
    auto view = make_tensor(params.ptr_row, make_layout(dims, params.dRow));
    assert(view(0, col, 0) == bias[col] && view(3, col, 0) == bias[col]);
    if (col != 0) assert(view(0, col - 1, 0) != view(0, col, 0));
    Bias zero(Bias::Params{nullptr, 0.f, {}}, storage);
    Bias nonzero(Bias::Params{nullptr, 9.f, {}}, storage);
    assert(zero.is_zero() && !nonzero.is_zero());
}

int main() {
    float* bias;
    auto status = cudaMallocManaged(&bias, 32 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) bias[i] = i + 1.f;
    verify<<<1, 32>>>(bias);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(bias);
    assert(status == cudaSuccess);
}
