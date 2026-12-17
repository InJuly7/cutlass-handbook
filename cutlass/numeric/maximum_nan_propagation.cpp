/* demo-meta
{
  "id": "cutlass.numeric.maximum_nan_propagation",
  "learned": false,
  "title": "maximum_with_nan_propogation · 在最大值比较中保留 NaN",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "maximum_with_nan_propogation": "在最大值比较中保留 NaN"
  },
  "knowledge_points": [
    "验证单侧 NaN 都会传递到结果。旧拼法是 maximum_with_nan_propagation 的兼容别名。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/functional.h>

int main() {
    using Historical=cutlass::maximum_with_nan_propogation<float>;
    using Current=cutlass::maximum_with_nan_propagation<float>;
    static_assert(std::is_same_v<Historical,Current>);
    const float nan=std::numeric_limits<float>::quiet_NaN();
    Historical compare;
    assert(compare(-2.f,5.f)==5.f);
    assert(std::isnan(compare(nan,5.f)) && std::isnan(compare(5.f,nan)));
}
