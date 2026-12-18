/* demo-meta
{
  "id": "cute.layout.max_common_vector",
  "learned": false,
  "title": "max_common_vector - 计算两个布局共同支持的连续向量长度",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "max_common_vector": "计算两个布局共同支持的连续向量长度"
  },
  "knowledge_points": [
    "同一个列优先布局可共同连续访问 4 个元素, 改为另一布局沿第二轴连续后, 只剩 1 个."
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.stride_type",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto col = make_layout(Shape<_4,_8>{}, Stride<_1,_8>{});
    constexpr auto row = make_layout(Shape<_4,_8>{}, Stride<_8,_1>{});
    assert(max_common_vector(col,col) == 4);
    assert(max_common_vector(col,row) == 1);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
