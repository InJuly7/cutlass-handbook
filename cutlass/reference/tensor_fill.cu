/* demo-meta
{
  "id": "cutlass.reference.tensor_fill",
  "learned": false,
  "title": "TensorFill · 填充指定常量",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TensorFill": "按 TensorView 的逻辑范围访问元素."
  },
  "knowledge_points": [
    "对有行间空位的视图填值. 只写逻辑坐标, 偏移 3 保持 0."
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
    cutlass::reference::device::TensorFill(view, 9);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(storage[0] == 9 && storage[7] == 9 && storage[3] == 0);
    status = cudaFree(storage);
    assert(status == cudaSuccess);
}
