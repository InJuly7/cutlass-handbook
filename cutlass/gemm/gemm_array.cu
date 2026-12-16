/* demo-meta
{
  "id": "cutlass.gemm.gemm_array",
  "learned": false,
  "title": "GemmArray · 用指针表选择每批数据的地址",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmArray": "每批矩阵的基地址由指针数组给出. 矩阵内部布局在所有批次间共享."
  },
  "knowledge_points": [
    "输入指针表反置两个批次的地址. 主机检查参数保存了指针表次序, 无需构造固定批次跨度."
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_batched"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_array.h>

using namespace cute;

int main() {
    using Row = cutlass::layout::RowMajor;
    using Op = cutlass::gemm::device::GemmArray<float, Row, float, Row, float, Row>;
    float a[12]{}, b[8]{}, c[8]{};
    float const* left[] = {a + 8, a};
    float const* right[] = {b, b + 4};
    float const* prior[] = {c, c + 4};
    float* output[] = {c, c + 4};
    Op::Arguments args{{2,2,2}, left, Row(2), right, Row(2), prior, Row(2),
                       output, Row(2), {1.f,0.f}, 2};
    assert(args.batch_count == 2);
    assert(args.ptr_A[0] == a + 8 && args.ptr_A[1] == a);
    assert(args.layout_A.stride(0) == 2);
}
