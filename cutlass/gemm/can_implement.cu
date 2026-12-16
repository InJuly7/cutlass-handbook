/* demo-meta
{
  "id": "cutlass.gemm.can_implement",
  "learned": false,
  "title": "can_implement · 检查给定参数",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "can_implement": "检查当前配置能否处理给定参数"
  },
  "knowledge_points": [
    "对当前标量布局做参数检查, 不启动设备操作. 通过检查不代表主机指针可供设备使用."
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_arguments",
    "cutlass.gemm.status"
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

    auto status = Gemm::can_implement(args);
    assert(status == cutlass::Status::kSuccess);
}
