/* demo-meta
{
  "id": "cute.arch.umma_tmem_alloc_mode",
  "learned": false,
  "title": "UMMA::TmemAllocMode · 为 Tensor Memory 片段选择分配模式",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "UMMA::TmemAllocMode": "选择允许或禁止半分区交错的 TMEM 布局策略"
  },
  "knowledge_points": [
    "1SM 片段默认使用 Interleaved。显式指定 NonInterleaved 会得到另一个片段类型，用于不能交错的 A 布局。"
  ],
  "prerequisites": [
    "cute.arch.umma_tmem_frg_1sm"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Default = UMMA::tmem_frg_1sm<cutlass::half_t, cutlass::half_t>;
    using Interleaved = UMMA::tmem_frg_1sm<
        cutlass::half_t, cutlass::half_t, UMMA::TmemAllocMode::Interleaved>;
    using NonInterleaved = UMMA::tmem_frg_1sm<
        cutlass::half_t, cutlass::half_t, UMMA::TmemAllocMode::NonInterleaved>;
    static_assert(std::is_same_v<Default, Interleaved>);
    static_assert(!std::is_same_v<Default, NonInterleaved>);
}
