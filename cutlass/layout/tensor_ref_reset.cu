/* demo-meta
{
  "id": "cutlass.layout.tensor_ref_reset",
  "learned": false,
  "title": "TensorRef::reset · 重新绑定指针和布局",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TensorRef::reset": "重绑定已有张量引用的地址，可同时替换布局"
  },
  "knowledge_points": [
    "一个 warp 核对两个重载。仅传指针时保持原行距 4，再传显式布局时以行距 6 访问第二个缓冲区。"
  ],
  "prerequisites": [
    "cutlass.layout.tensor_ref",
    "cutlass.layout.row_major",
    "cutlass.layout.matrix_coord"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/tensor_ref.h>

using Row = cutlass::layout::RowMajor;
using TensorRef = cutlass::TensorRef<int, Row>;

struct Storage {
    int original[32];
    int replacement[48];
    int packed[32];
    int padded[32];
};

__global__ void check_bindings(Storage* storage) {
    const int lane = threadIdx.x;
    const cutlass::MatrixCoord coordinate(lane / 4, lane % 4);
    TensorRef ref(storage->original, Row(4));
    ref.TensorRef::reset(storage->replacement);
    storage->packed[lane] = ref.at(coordinate);
    ref.TensorRef::reset(storage->replacement, Row(6));
    storage->padded[lane] = ref.at(coordinate);
}

int main() {
    Storage* storage = nullptr;
    auto status = cudaMallocManaged(&storage, sizeof(Storage));
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) storage->original[i] = -1;
    for (int i = 0; i < 48; ++i) storage->replacement[i] = 100 + i;
    check_bindings<<<1, 32>>>(storage);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane) {
        assert(storage->packed[lane] == 100 + lane);
        assert(storage->padded[lane] == 100 + lane / 4 * 6 + lane % 4);
        assert(storage->original[lane] == -1);
    }
    status = cudaFree(storage);
    assert(status == cudaSuccess);
}
