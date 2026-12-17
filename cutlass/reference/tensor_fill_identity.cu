/* demo-meta
{
  "id": "cutlass.reference.tensor_fill_identity",
  "learned": false,
  "title": "TensorFillIdentity · 写入单位矩阵",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TensorFillIdentity": "按 TensorView 的逻辑范围访问元素."
  },
  "knowledge_points": [
    "对角位置写 1, 其余逻辑位置写 0."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_view"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/reference/device/tensor_fill.h>
#include <cutlass/layout/matrix.h>

using namespace cute;

int main() {
    using Row = cutlass::layout::RowMajor;
    int* storage = nullptr;
    auto status = cudaMallocManaged(&storage, 10 * sizeof(int));
    assert(status == cudaSuccess);
    for (int i = 0; i < 10; ++i) storage[i] = 0;
    cutlass::TensorView<int, Row> view(storage, Row(5), {2,3});
    cutlass::reference::device::TensorFillIdentity(view);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(view.at({0,0}) == 1 && view.at({1,1}) == 1);
    assert(view.at({1,2}) == 0);
    status = cudaFree(storage);
    assert(status == cudaSuccess);
}
