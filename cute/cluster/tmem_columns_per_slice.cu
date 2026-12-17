/* demo-meta
{
  "id": "cute.cluster.tmem_columns_per_slice",
  "learned": false,
  "title": "ColumnsPerAllocationSlice · 读取 Tensor Memory 分配粒度",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ColumnsPerAllocationSlice": "读取 Tensor Memory 分配粒度"
  },
  "knowledge_points": [
    "单 CTA 和双 CTA 分配器均以 32 列为最小分配切片. 用该粒度检查 64 列对应两个切片."
  ],
  "prerequisites": [
    "cute.cluster.tmem_allocator_2sm"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/arch/tmem_allocator_sm100.hpp>

int main() {
    constexpr auto one = cute::TMEM::Allocator1Sm::ColumnsPerAllocationSlice;
    constexpr auto two = cute::TMEM::Allocator2Sm::ColumnsPerAllocationSlice;
    static_assert(one == 32 && two == one && 64 / one == 2);
}
