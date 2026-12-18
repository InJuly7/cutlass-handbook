/* demo-meta
{
  "id": "cute.layout.tuple_element_t",
  "learned": false,
  "title": "cute::tuple_element_t · 按索引提取形状元素的类型",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::tuple_element_t": "取得元组或形状中指定位置的类型"
  },
  "knowledge_points": [
    "读取 tile 的首轴和末轴类型。对嵌套的序列轴再取一层，区分静态整数和运行期整数。",
    "核对公开 tuple_element<I,T>::type 与简写 tuple_element_t<I,T> 的类型等价。"
  ],
  "prerequisites": [
    "cute.layout.make_shape",
    "cute.layout.make_tuple",
    "cute.layout.int"
  ]
}
*/
#include <type_traits>
#include <cute/container/tuple.hpp>
#include <cute/layout.hpp>

int main() {
    using TileShape = decltype(cute::make_shape(cute::_64{}, cute::_128{}, cute::_32{}));
    using HeadTile = cute::tuple_element_t<0, TileShape>;
    using DepthTile = cute::tuple_element_t<2, TileShape>;
    static_assert(std::is_same_v<HeadTile, cute::_64>);
    static_assert(std::is_same_v<DepthTile, cute::_32>);
    static_assert(std::is_same_v<typename cute::tuple_element<2, TileShape>::type, DepthTile>);

    using ProblemShape = decltype(cute::make_shape(cute::make_shape(cute::_4{}, 9), cute::_64{}));
    using SequenceMode = cute::tuple_element_t<0, ProblemShape>;
    static_assert(std::is_same_v<cute::tuple_element_t<0, SequenceMode>, cute::_4>);
    static_assert(std::is_same_v<cute::tuple_element_t<1, SequenceMode>, int>);
}
