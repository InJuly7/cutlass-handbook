/* demo-meta
{
  "id": "cutlass.runtime.block_fill_uniform",
  "learned": false,
  "title": "BlockFillRandomUniform · 生成范围内的均匀随机元素",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "BlockFillRandomUniform": "按指定种子、范围、元素数填充一段设备存储. 调用参数中上界在下界之前."
  },
  "knowledge_points": [
    "把 [-2,3] 的 32 个结果回读主机, 逐项检查范围."
  ],
  "prerequisites": [
    "cutlass.runtime.device_allocation"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/device_memory.h>
#include <cutlass/util/reference/device/tensor_fill.h>

using namespace cute;

int main() {
    cutlass::DeviceAllocation<float> x(32);
    cutlass::reference::device::BlockFillRandomUniform(x.get(), 32, 7, 3.f, -2.f);
    float values[32];
    auto status = cudaMemcpy(values, x.get(), sizeof(values), cudaMemcpyDeviceToHost);
    assert(status == cudaSuccess);
    for (float value : values) assert(value >= -2.f && value <= 3.f);
}
