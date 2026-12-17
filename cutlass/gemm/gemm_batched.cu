/* demo-meta
{
  "id": "cutlass.gemm.gemm_batched",
  "learned": false,
  "title": "GemmBatched · 分开设置主维步长和批次跨度",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmBatched": "用一个操作处理多个同形矩阵. 主维步长用于矩阵内部, 批次跨度用于跳到下一矩阵."
  },
  "knowledge_points": [
    "计算两批 2×2 乘加. A 每批留两个空位, 第一批结果为 4, 第二批为 8."
  ],
  "prerequisites": [
    "cutlass.gemm.run",
    "cutlass.runtime.device_allocation",
    "cutlass.layout.tensor_ref"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_batched.h>
#include <cutlass/util/device_memory.h>

using namespace cute;

int main() {
    using Row = cutlass::layout::RowMajor;
    using Op = cutlass::gemm::device::GemmBatched<float, Row, float, Row, float, Row>;
    float left[] = {1,1,1,1,99,99,2,2,2,2};
    float right[] = {2,2,2,2,2,2,2,2};
    float output[8]{};
    cutlass::DeviceAllocation<float> a(10), b(8), c(8);
    auto status = cudaMemcpy(a.get(), left, sizeof(left), cudaMemcpyHostToDevice);
    assert(status == cudaSuccess);
    status = cudaMemcpy(b.get(), right, sizeof(right), cudaMemcpyHostToDevice);
    assert(status == cudaSuccess);
    Op::Arguments args{{2,2,2}, {a.get(),2}, 6, {b.get(),2}, 4,
                       {c.get(),2}, 4, {c.get(),2}, 4, {1.f,0.f}, 2};
    Op op;
    auto result = op(args);
    assert(result == cutlass::Status::kSuccess);
    status = cudaMemcpy(output, c.get(), sizeof(output), cudaMemcpyDeviceToHost);
    assert(status == cudaSuccess);
    for (int i = 0; i < 8; ++i) assert(output[i] == (i < 4 ? 4.f : 8.f));
}
