/* demo-meta
{
  "id": "cutlass.gemm.host_tensor",
  "learned": false,
  "title": "HostTensor · 同时持有主机和设备存储",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "HostTensor": "同时持有主机和设备存储."
  },
  "knowledge_points": [
    "构造 1×1 的缓冲区, 容量为一个元素."
  ],
  "prerequisites": [
    "cutlass.layout.row_major"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>
#include <cutlass/util/host_tensor.h>

int main() {
    cutlass::HostTensor<int, cutlass::layout::RowMajor> x({1, 1});
    assert(x.capacity() == 1);
}
