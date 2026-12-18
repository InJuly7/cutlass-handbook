/* demo-meta
{
  "id": "cutlass.gemm.status",
  "learned": false,
  "title": "Status - 区分成功和失败",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Status": "CUTLASS 接口返回的状态码, 需要与 kSuccess 比较."
  },
  "knowledge_points": [
    "参数无效时不能按成功处理."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/cutlass.h>

int main() {
    using S = cutlass::Status;
    static_assert(S::kSuccess != S::kErrorInvalidProblem);
}
