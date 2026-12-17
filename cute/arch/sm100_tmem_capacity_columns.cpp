/* demo-meta
{
  "id": "cute.arch.sm100_tmem_capacity_columns",
  "learned": false,
  "title": "Sm100TmemCapacityColumns · 读取 SM100 TMEM 的列容量",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Sm100TmemCapacityColumns": "读取 SM100 TMEM 的列容量"
  },
  "knowledge_points": [
    "校验总列数为 512. 用常量检查两份 256 列的分区刚好用满容量."
  ],
  "prerequisites": []
}
*/
#include <cute/arch/tmem_capacity_sm100.hpp>

int main() {
    static_assert(cute::TMEM::Sm100TmemCapacityColumns == 512);
    static_assert(2 * 256 == cute::TMEM::Sm100TmemCapacityColumns);
}
