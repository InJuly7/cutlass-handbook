/* demo-meta
{
  "id": "cutlass.gemm.device_gemm",
  "learned": false,
  "title": "device::Gemm · 绑定输入输出类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "device::Gemm": "由元素类型和布局实例化可在主机端调用的矩阵乘对象"
  },
  "knowledge_points": [
    "本例用 float 累加, A 和 B 都按列主序解释."
  ],
  "prerequisites": [
    "cutlass.layout.column_major"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/device/gemm.h>

using Col = cutlass::layout::ColumnMajor;
using Gemm = cutlass::gemm::device::Gemm<float, Col, float, Col, float, Col>;

int main() {
    static_assert(std::is_same_v<Gemm::ElementAccumulator, float>);
    static_assert(std::is_same_v<Gemm::LayoutA, Col>);
    static_assert(std::is_same_v<Gemm::LayoutB, Col>);
}
