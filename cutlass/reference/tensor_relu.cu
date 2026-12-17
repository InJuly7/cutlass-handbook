/* demo-meta
{
  "id": "cutlass.reference.tensor_relu",
  "learned": false,
  "title": "TensorReLu · 对设备张量原地应用阈值",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TensorReLu": "通过 TensorView 的逻辑坐标原地把低于阈值的元素提升到阈值."
  },
  "knowledge_points": [
    "分别使用默认阈值 0 和显式阈值 2. 核对未包含在视图范围的行尾元素不参与操作."
  ],
  "prerequisites": [
    "cutlass.layout.tensor_view",
    "cutlass.runtime.device_allocation"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/tensor_view.h>
#include <cutlass/util/reference/device/tensor_relu.h>

void check(cudaError_t status) { assert(status == cudaSuccess); }

int main() {
    using Row = cutlass::layout::RowMajor;
    float* storage;
    check(cudaMallocManaged(&storage, 6 * sizeof(float)));
    storage[0] = -3;
    storage[1] = 1;
    storage[2] = -9;
    storage[3] = -1;
    storage[4] = 4;
    storage[5] = -8;
    cutlass::TensorView<float, Row> matrix(storage, Row(3), {2, 2});

    cutlass::reference::device::TensorReLu(matrix);
    check(cudaDeviceSynchronize());
    assert(storage[0] == 0 && storage[1] == 1);
    assert(storage[3] == 0 && storage[4] == 4);

    cutlass::reference::device::TensorReLu(matrix, 2.0f);
    check(cudaDeviceSynchronize());
    assert(storage[0] == 2 && storage[1] == 2);
    assert(storage[3] == 2 && storage[4] == 4);
    assert(storage[2] == -9 && storage[5] == -8);
    check(cudaFree(storage));
}
