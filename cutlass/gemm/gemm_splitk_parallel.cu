/* demo-meta
{
  "id": "cutlass.gemm.gemm_splitk_parallel",
  "learned": false,
  "title": "GemmSplitKParallel · 为 K 分片保留部分结果空间",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmSplitKParallel": "将同一输出的归约轴分给多个块, 先写入部分结果, 再归约. 调用方需按参数分配工作区."
  },
  "knowledge_points": [
    "查询 2 和 4 个分片的工作区, 核对它随分片数增加. 这里只验证参数与空间."
  ],
  "prerequisites": [
    "cutlass.gemm.get_workspace_size",
    "cutlass.layout.column_major"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_splitk_parallel.h>

using namespace cute;

int main() {
    using Col = cutlass::layout::ColumnMajor;
    using Op = cutlass::gemm::device::GemmSplitKParallel<float, Col, float, Col, float, Col>;
    Op::Arguments args{{32,32,128}, {nullptr,32}, {nullptr,128},
                       {nullptr,32}, {nullptr,32}, {1.f,0.f}, 2};
    auto two = Op::get_workspace_size(args);
    args.split_k_slices = 4;
    auto four = Op::get_workspace_size(args);
    assert(two > 0 && four == 2 * two);
}
