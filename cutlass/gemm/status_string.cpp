/* demo-meta
{
  "id": "cutlass.gemm.status_string",
  "learned": false,
  "title": "cutlassGetStatusString - 把 CUTLASS 状态转换成诊断文本",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlassGetStatusString": "用于在主机输出运算状态对应的错误信息."
  },
  "knowledge_points": [
    "检查成功, 无效问题和无效状态分别产生可区分的诊断."
  ],
  "prerequisites": [
    "cutlass.gemm.status"
  ]
}
*/
#include <cassert>
#include <string_view>
#include <cutlass/cutlass.h>

int main() {
    using S = cutlass::Status;
    const std::string_view ok = cutlass::cutlassGetStatusString(S::kSuccess);
    const std::string_view issue = cutlass::cutlassGetStatusString(S::kErrorInvalidProblem);
    const std::string_view invalid = cutlass::cutlassGetStatusString(S::kInvalid);
    assert(ok == "Success");
    assert(!issue.empty() && issue != ok && issue != invalid);
}
