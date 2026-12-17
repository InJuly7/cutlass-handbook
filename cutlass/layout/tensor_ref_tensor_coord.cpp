/* demo-meta
{
  "id": "cutlass.layout.tensor_ref_tensor_coord",
  "learned": false,
  "title": "TensorRef::TensorCoord · 读取逻辑坐标类型",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorRef::TensorCoord": "取得该布局或张量视图使用的逻辑坐标类型。"
  },
  "knowledge_points": [
    "以行主序和 PitchLinear 分别构造引用，验证坐标类型由布局决定。"
  ],
  "prerequisites": [
    "cutlass.layout.tensor_ref",
    "cutlass.layout.row_major_tensor_coord",
    "cutlass.layout.pitch_linear_tensor_coord"
  ]
}
*/
#include <type_traits>
#include <cutlass/layout/matrix.h>
#include <cutlass/layout/pitch_linear.h>
#include <cutlass/tensor_ref.h>

template<class Layout>
void check_coordinate() {
    using TensorRef = cutlass::TensorRef<float, Layout>;
    static_assert(std::is_same_v<typename TensorRef::TensorCoord, typename Layout::TensorCoord>);
}

int main() {
    check_coordinate<cutlass::layout::RowMajor>();
    check_coordinate<cutlass::layout::PitchLinear>();
}
