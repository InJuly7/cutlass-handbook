/* demo-meta
{
  "id": "cutlass.runtime.kernel_info",
  "learned": false,
  "title": "KernelHardwareInfo - 保存设备调度信息",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelHardwareInfo": "保存传给设备调度器的设备编号和 SM 数量. 提供查询当前设备属性的入口."
  },
  "knowledge_points": [
    "默认初始化硬件信息对象, 作为设备调度器的配置参数. 设备编号和 SM 数由后续成员实验分别验证."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/kernel_hardware_info.h>

int main() {
    static_assert(std::is_default_constructible_v<cutlass::KernelHardwareInfo>);
    cutlass::KernelHardwareInfo info{};
    assert(sizeof(info) >= 2 * sizeof(int));
}
