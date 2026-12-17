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
    "分别核对均匀分布的范围和高斯分布的均值、标准差."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/util/distribution.h>

int main() {
    cutlass::Distribution dist;
    dist.set_uniform(-2.0, 3.0, 4);
    assert(dist.kind == cutlass::Distribution::Uniform);
    auto [lower, upper, nan_fraction] = dist.uniform;
    assert(lower == -2.0 && upper == 3.0 && nan_fraction == 0.0);
    assert(dist.int_scale == 4);

    dist.set_gaussian(2.0, 0.5, 6);
    assert(dist.kind == cutlass::Distribution::Gaussian);
    assert(dist.gaussian.mean == 2.0 && dist.gaussian.stddev == 0.5);
    assert(dist.int_scale == 6);
}
