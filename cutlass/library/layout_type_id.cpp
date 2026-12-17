/* demo-meta
{
  "id": "cutlass.library.layout_type_id",
  "learned": false,
  "title": "cutlass::library::LayoutTypeID · 用运行期值描述矩阵布局",
  "standard": "c++17",
  "section": "cutlass/library",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::library::LayoutTypeID": "以枚举值表达传给 CUTLASS Library 的行主序、列主序等存储约定."
  },
  "knowledge_points": [
    "按运行期筛选条件挑出两个列主序操作数的位置."
  ],
  "prerequisites": []
}
*/
#include <array>
#include <cassert>
#include <cutlass/library/types.h>

int main() {
    using Format = cutlass::library::LayoutTypeID;
    constexpr std::array<Format, 3> requested{
        Format::kColumnMajor, Format::kRowMajor, Format::kColumnMajor
    };
    unsigned selected = 0;
    for (unsigned i = 0; i < requested.size(); ++i)
        if (requested[i] == Format::kColumnMajor) selected |= 1u << i;
    assert(selected == 0b101);
}
