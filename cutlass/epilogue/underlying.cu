/* demo-meta
{
  "id": "cutlass.epilogue.underlying",
  "learned": false,
  "title": "to_underlying_arguments · 把调用参数转换成设备参数",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "to_underlying_arguments": "根据问题形状和工作区生成节点执行时读取的 Params. 转换细节取决于具体节点."
  },
  "knowledge_points": [
    "列广播节点保留原指针, 并将空指针回退值从 float 转成 double."
  ],
  "prerequisites": [
    "cutlass.epilogue.col_broadcast"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;

using namespace cutlass::epilogue::fusion;

int main() {
    using Bias = Sm90ColBroadcast<0, Shape<_64,_64,_16>, float, double>;
    Bias::Arguments args{nullptr, 0.5f, {}};
    auto params = Bias::to_underlying_arguments(make_shape(64,64,16,1), args, nullptr);
    static_assert(std::is_same_v<decltype(params.null_default), double>);
    assert(params.ptr_col == nullptr && params.null_default == 0.5);
}
