/* demo-meta
{
  "id": "cutlass.scatter.bias",
  "learned": false,
  "title": "C 广播而 D 不广播",
  "standard": "c++17",
  "section": "cutlass/scatter",
  "kind": "host",
  "tags": [
    "flux",
    "bias"
  ],
  "knowledge_points": [
    "make_cute_packed_stride 生成连续的 D(M,N,L) 步长",
    "C 的 M 和 L 步长为零, 所有行共享长度为 N 的偏置"
  ],
  "prerequisites": [
    "cute.layout.transpose",
    "cutlass.gemm.builder"
  ],
  "references": [
    "https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/gemm_rs/gemm_v3_reduce_scatter.hpp#L300-L341"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/packed_stride.hpp>

using namespace cute;

int main() {
    auto shape = make_shape(3, 4, 1);
    auto bias = make_layout(shape, make_stride(_0{}, _1{}, _0{}));
    using Row = Stride<int64_t, _1, int64_t>;
    auto output = make_layout(shape, cutlass::make_cute_packed_stride(Row{}, shape));
    int c[] = {10,20,30,40}, d[12]{};
    for (int m = 0; m < 3; ++m)
        for (int n = 0; n < 4; ++n)
            d[output(m,n,0)] = m + c[bias(m,n,0)];
    for (int i = 0; i < 12; ++i)
        assert(d[i] == i/4 + 10*(i%4+1));
}
