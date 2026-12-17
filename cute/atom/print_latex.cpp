/* demo-meta
{
  "id": "cute.atom.print_latex",
  "learned": false,
  "title": "print_latex · 绘制线程和值的分块映射",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "print_latex": "将分块复制或乘加计划的线程和值映射写成 LaTeX TikZ 源码"
  },
  "knowledge_points": [
    "TiledCopy 的两个 TikZ 网格分别描述源和目的位置。",
    "TiledMMA 的三个 TikZ 网格分别描述输出 C、输入 A 和输入 B。",
    "这里两个计划都使用 32 个线程。无参数时输出复制图，传入 mma 时输出乘加图。"
  ],
  "prerequisites": [
    "cute.atom.make_tiled_copy",
    "cute.atom.make_tiled_mma"
  ]
}
*/
#include <string_view>
#include <cute/tensor.hpp>
#include <cute/util/print_latex.hpp>

using namespace cute;

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string_view{argv[1]} == "mma") {
        auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});
        static_assert(size(mma) == 32);
        print_latex(mma);
    } else {
        using Atom = Copy_Atom<UniversalCopy<int>, int>;
        auto threads = make_layout(make_shape(_8{}, _4{}));
        auto copy = make_tiled_copy(Atom{}, threads, make_layout(make_shape(_1{}, _1{})));
        static_assert(size(copy) == 32);
        print_latex(copy);
    }
}
