/* demo-meta
{
  "id": "cutlass.gemm.initialize",
  "learned": false,
  "title": "initialize · 准备设备端参数",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "initialize": "绑定本次参数和工作区"
  },
  "knowledge_points": [
    "一次初始化绑定三个设备指针, 不提交运行."
  ],
  "prerequisites": [
    "cutlass.gemm.can_implement",
    "cutlass.gemm.get_workspace_size",
    "cutlass.gemm.allocation"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/device/gemm.h>

using Col = cutlass::layout::ColumnMajor;
using Gemm = cutlass::gemm::device::Gemm<float, Col, float, Col, float, Col>;

#include <cutlass/util/device_memory.h>

int main() {
    cutlass::device_memory::allocation<float> a(6), b(12), c(8);
    Gemm::Arguments args({2,4,3}, {a.get(),2}, {b.get(),3},
                         {c.get(),2}, {c.get(),2}, {1.f,0.f});
    Gemm op;
    auto status = op.initialize(args);
    assert(status == cutlass::Status::kSuccess);
}
