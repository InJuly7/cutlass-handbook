/* demo-meta
{
  "id": "cutlass.gemm.get_workspace_size",
  "learned": false,
  "title": "get_workspace_size · 查询工作区字节数",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "get_workspace_size": "查询额外存储字节数"
  },
  "knowledge_points": [
    "本例没有拆分 K, 不需要额外工作区."
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_arguments"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/device/gemm.h>

using Col = cutlass::layout::ColumnMajor;
using Gemm = cutlass::gemm::device::Gemm<float, Col, float, Col, float, Col>;

int main() {
    float a[6]{}, b[12]{}, c[8]{};
    Gemm::Arguments args({2,4,3}, {a,2}, {b,3}, {c,2}, {c,2}, {2.f,-1.f});
    auto bytes = Gemm::get_workspace_size(args);
    assert(bytes == 0);
}
