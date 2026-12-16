/* demo-meta
{
  "id": "cutlass.epilogue.src_fetch",
  "learned": false,
  "title": "Sm90SrcFetch · 读取源矩阵",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90SrcFetch": "取得原输出矩阵的值"
  },
  "knowledge_points": [
    "从源矩阵取值的叶节点无需额外的标量参数."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cutlass::epilogue::fusion;

int main() {
    using Leaf = Sm90SrcFetch<float>;
    static_assert(std::is_empty_v<Leaf::Arguments>);
}
