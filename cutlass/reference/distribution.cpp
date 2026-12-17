/* demo-meta
{
  "id": "cutlass.reference.distribution",
  "learned": false,
  "title": "cutlass::Distribution · 配置参考数据的分布",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::Distribution": "用带标签的配置保存分布及量化设置. 切换标签后读取相应的参数."
  },
  "knowledge_points": [
    "核对均匀分布、高斯分布和等差序列的参数，以及全零和全一的标签。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/util/distribution.h>

int main() {
    cutlass::Distribution dist;
    assert(dist.kind == cutlass::Distribution::Invalid);
    dist.set_uniform(-2.0, 3.0, 4);
    assert(dist.kind == cutlass::Distribution::Uniform);
    auto [lower, upper, nan_fraction] = dist.uniform;
    assert(lower == -2.0 && upper == 3.0 && nan_fraction == 0.0);
    assert(dist.int_scale == 4);

    dist.set_gaussian(2.0, 0.5, 6);
    assert(dist.kind == cutlass::Distribution::Gaussian);
    assert(dist.gaussian.mean == 2.0 && dist.gaussian.stddev == 0.5);
    assert(dist.int_scale == 6);

    dist.set_sequential(1.0, 0.25, 2);
    assert(dist.kind == cutlass::Distribution::Sequential);
    assert(dist.sequential.start == 1.0 && dist.sequential.delta == 0.25);
    assert(dist.int_scale == 2);

    const auto fill_value = [](cutlass::Distribution::Kind kind) {
        assert(kind == cutlass::Distribution::AllZeros || kind == cutlass::Distribution::AllOnes);
        return kind == cutlass::Distribution::AllOnes ? 1 : 0;
    };
    assert(fill_value(cutlass::Distribution::AllZeros) == 0);
    assert(fill_value(cutlass::Distribution::AllOnes) == 1);
}
