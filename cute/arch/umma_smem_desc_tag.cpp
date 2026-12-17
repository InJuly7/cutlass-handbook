/* demo-meta
{
  "id": "cute.arch.umma_smem_desc_tag",
  "learned": false,
  "title": "UMMA::smem_desc · 标记 UMMA 共享内存操作数的连续轴",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "UMMA::smem_desc": "以连续轴为模板参数标记共享内存操作数，其值保留描述符迭代器接口"
  },
  "knowledge_points": [
    "K 连续与 MN 连续是不同的标记类型。两者解引用都返回 SmemDescriptor，描述符存储本身保持 64 位。"
  ],
  "prerequisites": [
    "cute.arch.umma_major",
    "cute.arch.umma_smem_descriptor"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using K = UMMA::smem_desc<UMMA::Major::K>;
    using MN = UMMA::smem_desc<UMMA::Major::MN>;
    static_assert(!std::is_same_v<K, MN>);
    constexpr K k{};
    constexpr MN mn{};
    static_assert(std::is_same_v<decltype(*k), UMMA::SmemDescriptor>);
    static_assert(std::is_same_v<decltype(*mn), UMMA::SmemDescriptor>);
    static_assert(sizeof(k) == sizeof(uint64_t) && sizeof(mn) == sizeof(uint64_t));
}
