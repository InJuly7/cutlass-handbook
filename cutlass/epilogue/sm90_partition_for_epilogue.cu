/* demo-meta
{
  "id": "cutlass.epilogue.sm90_partition_for_epilogue",
  "learned": false,
  "title": "sm90_partition_for_epilogue · 按尾处理子块和线程划分输出张量",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "sm90_partition_for_epilogue": "按尾处理子块和线程划分输出张量"
  },
  "knowledge_points": [
    "把 8×8 张量拆成两个 8×4 尾处理子块. 每个 lane 在第二子块的元素比第一个大 32. 同时核对源分片与目的分片."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_copy",
    "cute.atom.universal_copy",
    "cute.atom.partition_s",
    "cute.atom.partition_d",
    "cute.tensor.make_tensor"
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
    int matrix[64];
    for (int i = 0; i < 64; ++i) matrix[i] = i;
    auto matrix_view = make_tensor(matrix + 0, make_layout(make_shape(_8{}, _8{})));
    auto subtile = make_shape(_8{}, _4{});
    auto tiled = make_tiled_copy(Copy_Atom<UniversalCopy<int>,int>{},
                                make_layout(subtile), make_layout(make_shape(_1{}, _1{})));
    for (int lane = 0; lane < 32; ++lane) {
        auto src = fusion::detail::sm90_partition_for_epilogue<true>(matrix_view, subtile, tiled, lane);
        auto dst = fusion::detail::sm90_partition_for_epilogue<false>(matrix_view, subtile, tiled, lane);
        assert(src(0,0,0,0,0) == lane && src(0,0,0,0,1) == lane + 32);
        assert(dst(0,0,0,0,1) == src(0,0,0,0,1));
    }
}
