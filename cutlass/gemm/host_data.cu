/* demo-meta
{
  "id": "cutlass.gemm.host_data",
  "learned": false,
  "title": "host_data · 取得主机副本的起始指针",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "host_data": "取得主机副本的起始指针."
  },
  "knowledge_points": [
    "通过指针改写主机值, 再次访问仍读到 9."
  ],
  "prerequisites": [
    "cutlass.gemm.host_tensor"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/util/host_tensor.h>

int main() {
    cutlass::HostTensor<int, cutlass::layout::RowMajor> x({1, 1});
    int* ptr = x.host_data();
    ptr[0] = 9;
    assert(x.host_data()[0] == 9);
}
