/* demo-meta
{
  "id": "cutlass.gemm.shared_memory_clear_option",
  "learned": false,
  "title": "SharedMemoryClearOption · 选择主循环的共享内存清零策略",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "SharedMemoryClearOption": "区分保留原状态、越界加载填零以及显式清零末级共享缓冲区。"
  },
  "knowledge_points": [
    "只有 kZfill 要求将各次越界加载的目标槽填为零。"
  ],
  "prerequisites": []
}
*/
#include <cutlass/gemm/gemm_enumerated_types.h>
template <cutlass::gemm::SharedMemoryClearOption Mode>
constexpr bool fills_out_of_bounds() {
    return Mode == cutlass::gemm::SharedMemoryClearOption::kZfill;
}

int main() {
    using Policy = cutlass::gemm::SharedMemoryClearOption;
    static_assert(!fills_out_of_bounds<Policy::kNone>());
    static_assert(fills_out_of_bounds<Policy::kZfill>());
    static_assert(!fills_out_of_bounds<Policy::kClearLastStage>());
}
