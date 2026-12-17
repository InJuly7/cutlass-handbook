/* demo-meta
{
  "id": "cute.arch.scale_out",
  "learned": false,
  "title": "ScaleOut · 是否使用旧的累加值",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ScaleOut": "Zero 忽略原累加值, One 保留其贡献."
  },
  "knowledge_points": [
    "这里检查两个控制值的编码, 不发起矩阵乘加."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>

int main() {
    using Scale = cute::SM90::GMMA::ScaleOut;
    static_assert(int(Scale::Zero) == 0 && int(Scale::One) == 1);
}
