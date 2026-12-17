/* demo-meta
{
  "id": "cute.tensor.outer_partition",
  "learned": false,
  "title": "outer_partition · 固定块内坐标并取出各块对应的元素",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "outer_partition": "固定块内坐标并取出各块对应的元素"
  },
  "knowledge_points": [
    "把 12 个槽位按 3 个元素分块，再取每块内索引 1。结果为 1、4、7、10。"
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    int values[12];
    for (int i=0; i<12; ++i) values[i]=i;
    auto view = make_tensor(values+0, make_layout(_12{}));
    auto lanes = outer_partition(view, _3{}, _1{});
    for (int i=0; i<4; ++i) assert(lanes(i)==3*i+1);
}
