/* demo-meta
{
  "id": "cutlass.gemm.min_workspace_alignment",
  "learned": false,
  "title": "MinWorkspaceAlignment · 对齐工作区内各段起点",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MinWorkspaceAlignment": "对齐工作区内各段起点"
  },
  "knowledge_points": [
    "从已对齐的基地址逐段累加字节数并向上取整，验证每段起点、间隔和最终所需容量。"
  ],
  "prerequisites": [
    "cutlass.layout.round_nearest"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <cutlass/fast_math.h>
#include <cutlass/workspace.h>

int main() {
    constexpr int alignment = cutlass::MinWorkspaceAlignment;
    static_assert(alignment == 16);
    alignas(alignment) std::uint8_t workspace[64]{};
    const int barriers = 0;
    const int scheduler = cutlass::round_nearest(barriers + 11, alignment);
    const int partials = cutlass::round_nearest(scheduler + 19, alignment);
    const int bytes = cutlass::round_nearest(partials + 7, alignment);
    assert(scheduler == 16 && partials == 48 && bytes == 64);
    assert(reinterpret_cast<std::uintptr_t>(workspace + scheduler) % alignment == 0);
    assert(reinterpret_cast<std::uintptr_t>(workspace + partials) % alignment == 0);
    assert(barriers + 11 <= scheduler && scheduler + 19 <= partials && partials + 7 <= bytes);
}
