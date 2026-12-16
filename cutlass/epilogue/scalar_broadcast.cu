/* demo-meta
{
  "id": "cutlass.epilogue.scalar_broadcast",
  "learned": false,
  "title": "Sm90ScalarBroadcast · 保存广播常量",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90ScalarBroadcast": "将一个标量作为各位置共用的输入"
  },
  "knowledge_points": [
    "按值传入 2, 默认标量指针为空."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cutlass::epilogue::fusion;

int main() {
    Sm90ScalarBroadcast<float>::Arguments args{{2.f}};
    assert(args.scalars[0] == 2.f);
    assert(args.scalar_ptrs[0] == nullptr);
}
