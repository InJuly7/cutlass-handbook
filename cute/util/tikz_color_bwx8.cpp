/* demo-meta
{
  "id": "cute.util.tikz_color_bwx8",
  "learned": false,
  "title": "TikzColor_BWx8 · 按元素序号重复使用八种灰度",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TikzColor_BWx8": "提供 TikZ 布局可视化的颜色函数，索引每增加 8 重复。"
  },
  "knowledge_points": [
    "核对八个颜色的具体顺序及第二组八个索引的重复行为。"
  ],
  "prerequisites": [
    "cute.atom.print_latex"
  ]
}
*/
#include <array>
#include <cassert>
#include <string_view>
#include <cute/util/print_latex.hpp>

int main() {
    const cute::TikzColor_BWx8 color{};
    const std::array<std::string_view, 8> expected{
        "black!00", "black!40", "black!20", "black!60",
        "black!10", "black!50", "black!30", "black!70"};
    for (int i = 0; i < 16; ++i)
        assert(color(i) == expected[i % 8]);
}
