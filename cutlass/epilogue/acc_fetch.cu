/* demo-meta
{
  "id": "cutlass.epilogue.acc_fetch",
  "learned": false,
  "title": "Sm90AccFetch · 读取累加器",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90AccFetch": "取得累加器值"
  },
  "knowledge_points": [
    "从累加器取值的叶节点无需额外的标量参数."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cutlass::epilogue::fusion;

int main() {
    using Leaf = Sm90AccFetch;
    static_assert(std::is_empty_v<Leaf::Arguments>);
}
