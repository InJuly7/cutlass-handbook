/* demo-meta
{
  "id": "cutlass.epilogue.lin_comb_per_col_bias",
  "learned": false,
  "title": "LinCombPerColBias · 为每个输出列设置独立偏置",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinCombPerColBias": "为每个输出列设置独立偏置"
  },
  "knowledge_points": [
    "N 步长为 1, M 步长为 0. 同一列跨行复用偏置, 换列后读到不同值."
  ],
  "prerequisites": [
    "cutlass.epilogue.fusion_callbacks",
    "cutlass.epilogue.row_broadcast"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;
namespace fusion = cutlass::epilogue::fusion;

int main() {
    using Dispatch = cutlass::epilogue::Sm90TmaWarpSpecialized<2, 2, 8, false, false>;
    using Tile = Shape<_128, _128, _64>;
    using Subtile = Shape<_64, _32>;

    using Tag = fusion::LinCombPerColBias<float, float>;
    using Callbacks = fusion::FusionCallbacks<Dispatch, Tag, Tile, Subtile>;
    Callbacks::Arguments args{};
    float bias[]{3, 7};
    args.bias_ptr = bias;
    auto index = make_layout(make_shape(2, 2, 1), args.dBias);
    assert(args.bias_ptr[index(0, 0, 0)] == 3 && args.bias_ptr[index(1, 0, 0)] == 3);
    assert(args.bias_ptr[index(0, 1, 0)] == 7);
}
