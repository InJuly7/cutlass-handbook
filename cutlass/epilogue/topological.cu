/* demo-meta
{
  "id": "cutlass.epilogue.topological",
  "learned": false,
  "title": "Sm90TopologicalVisitor · 按依赖顺序绑定节点",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90TopologicalVisitor": "用边表为每个节点声明来自先前节点的输入. 节点和边表的条目数要一致."
  },
  "knowledge_points": [
    "前两个节点分别取累加器和源矩阵. 最后的减法节点按编号 0,1 接收输入. 只验证参数类型."
  ],
  "prerequisites": [
    "cutlass.epilogue.seq",
    "cutlass.epilogue.tuple",
    "cutlass.epilogue.acc_fetch",
    "cutlass.epilogue.src_fetch",
    "cutlass.epilogue.sm90_compute",
    "cutlass.epilogue.minus",
    "cute.layout.rank"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;

using namespace cutlass::epilogue::fusion;

int main() {
    using Edges = cute::tuple<cute::seq<>, cute::seq<>, cute::seq<0,1>>;
    using Sub = Sm90Compute<cutlass::minus, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
    using Graph = Sm90TopologicalVisitor<float, Edges, Sm90AccFetch, Sm90SrcFetch<float>, Sub>;
    static_assert(rank(Edges{}) == 3);
    static_assert(sizeof(Graph::Arguments) > 0);
}
