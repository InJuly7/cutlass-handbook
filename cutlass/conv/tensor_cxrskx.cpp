/* demo-meta
{
  "id": "cutlass.conv.tensor_cxrskx",
  "learned": false,
  "title": "TensorCxRSKx · 交错存储卷积滤波器的输入通道",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorCxRSKx": "将滤波器输入通道拆成分组坐标和组内坐标. 同一输出通道的组内输入通道相邻."
  },
  "knowledge_points": [
    "在 16 通道一组的 1×1 滤波器中核对组内、输出通道及跨组地址差."
  ],
  "prerequisites": [
    "cutlass.conv.tensor4d_coord"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/tensor.h>

int main() {
    auto filter = cutlass::layout::TensorCxRSKx<16>::packed({16, 1, 1, 32});
    assert(filter({0, 0, 0, 1}) == 1);
    assert(filter({1, 0, 0, 0}) == 16);
    assert(filter({0, 0, 0, 16}) == 256);
}
