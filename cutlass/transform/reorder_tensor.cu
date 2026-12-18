/* demo-meta
{
  "id": "cutlass.transform.reorder_tensor",
  "learned": false,
  "title": "cutlass::reorder_tensor · 按新布局重排显存中的张量",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::reorder_tensor": "对同一逻辑坐标重新排列物理地址。原地重载经临时设备缓冲写回。"
  },
  "knowledge_points": [
    "将 16×128 矩阵从行主序改为列主序，逐个核对线性地址上的数值。"
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.make_stride"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/mixed_dtype_utils.hpp>

int main() {
    using namespace cute;
    constexpr int rows = 16;
    constexpr int columns = 128;
    constexpr int length = rows * columns;
    int* buffer = nullptr;
    if (cudaMallocManaged(&buffer, length * sizeof(int)) != cudaSuccess) return 1;

    const auto shape = make_shape(_16{}, _128{}, _1{});
    const auto row_major = make_layout(shape, make_stride(_128{}, _1{}, Int<length>{}));
    const auto column_major = make_layout(shape, make_stride(_1{}, _16{}, Int<length>{}));
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < columns; ++col) {
            buffer[row * columns + col] = 1000 * row + col;
        }
    }

    cutlass::reorder_tensor(buffer, row_major, column_major);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < columns; ++col) {
            assert(buffer[col * rows + row] == 1000 * row + col);
        }
    }
    return cudaFree(buffer) == cudaSuccess ? 0 : 1;
}
