/* demo-meta
{
  "id": "cutlass.layout.coord_product",
  "learned": false,
  "title": "product · 元素数与批间步长",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "product": "相乘 CUTLASS 坐标对象的分量。可用于尺寸坐标，也可沿用到 GemmCoord 返回的二维视图。"
  },
  "knowledge_points": [
    "核对 GEMM 的三个尺寸分量的乘积，并用 m、n 两轴求一个紧凑矩阵的批间步长。"
  ],
  "prerequisites": [
    "cutlass.layout.gemm_coord",
    "cutlass.layout.matrix_coord"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>

int main() {
    const cutlass::gemm::GemmCoord problem(8, 6, 4);
    assert(problem.product() == 192);
    assert(problem.mn().product() == 48);
    assert(problem.mk().product() == 32);
}
