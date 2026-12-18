/* demo-meta
{
  "id": "cute.layout.idx2crd",
  "learned": false,
  "title": "idx2crd - 把线性索引分解成坐标",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "idx2crd": "在紧凑形状中还原坐标. 默认首轴变化最快, 也支持显式紧凑步长."
  },
  "knowledge_points": [
    "同一索引 13 在 4x8 形状的两种紧凑步长下还原为 (1, 3) 和 (1, 5).",
    "层次形状 (2,(3,4)) 下, 线性编号 17 或顶层平坦坐标 (1,8) 还原为 (1,(2,2))."
  ],
  "prerequisites": [
    "cute.layout.make_shape",
    "cute.layout.make_stride",
    "cute.layout.make_tuple",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

__global__ void probe() {
    const auto extent = cute::make_shape(4, 8);
    const auto [col_major_i, col_major_j] = cute::idx2crd(13, extent);
    assert(col_major_i == 1 && col_major_j == 3);

    const auto row_major_stride = cute::make_stride(8, 1);
    const auto [row_major_i, row_major_j] = cute::idx2crd(13, extent, row_major_stride);
    assert(row_major_i == 1 && row_major_j == 5);

    {
        using namespace cute;
        auto nested = make_shape(_2{}, make_shape(_3{}, _4{}));
        auto from_linear = idx2crd(17, nested);
        auto from_flat = idx2crd(make_tuple(1, 8), nested);
        assert(from_linear == from_flat);
        assert((get<0>(from_linear) == 1 && get<1, 0>(from_linear) == 2 && get<1, 1>(from_linear) == 2));
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
