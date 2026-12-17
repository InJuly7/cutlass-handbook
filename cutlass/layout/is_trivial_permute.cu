/* demo-meta
{
  "id": "cutlass.layout.is_trivial_permute",
  "learned": false,
  "title": "cutlass::layout::is_trivial_permute · 识别占位的无重排类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::layout::is_trivial_permute": "在编译期识别 NoPermute, 可据此跳过重排地址计算."
  },
  "knowledge_points": [
    "核对 NoPermute 为真，实际四维重排类型为假."
  ],
  "prerequisites": [
    "cutlass.layout.no_permute",
    "cutlass.layout.tensor_4d_permute_0213_row_major"
  ]
}
*/
#include <cutlass/layout/permute.h>

int main() {
    using Identity = cutlass::layout::NoPermute;
    using Reorder = cutlass::layout::Tensor4DPermute0213RowMajor<2, 2>;
    static_assert(cutlass::layout::is_trivial_permute<Identity>);
    static_assert(!cutlass::layout::is_trivial_permute<Reorder>);
}
