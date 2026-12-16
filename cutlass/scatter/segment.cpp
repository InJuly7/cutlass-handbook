/* demo-meta
{
  "id": "cutlass.scatter.segment",
  "learned": false,
  "title": "按通信分段重排 CTA 的访问顺序",
  "standard": "c++17",
  "section": "cutlass/scatter",
  "kind": "host",
  "tags": [
    "flux",
    "segment"
  ],
  "knowledge_points": [
    "GemmCoord 区分 tile 网格和实际矩阵形状",
    "段内先沿 M 再沿 N 遍历, 交换两个等长段后验证覆盖性"
  ],
  "prerequisites": [
    "cutlass.scatter.bias"
  ],
  "references": [
    "https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/gemm_rs/tile_scheduler/threadblock_swizzle_pcie.hpp#L83-L111"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>

using cutlass::gemm::GemmCoord;

int main() {
    GemmCoord grid(4, 3, 1);
    constexpr int rows = 2;
    int hits[4][3]{};
    // 两段分别覆盖行块 [0,2) 和 [2,4), 假定第二段优先.
    int start[] = {2, 0};
    for (int i = 0; i < grid.m() * grid.n(); ++i) {
        int segment = (i / grid.n()) / rows;
        int local = i % (rows * grid.n());
        GemmCoord tile(start[segment] + local % rows, local / rows, 0);
        if (i == 1) assert(tile.m() == 3 && tile.n() == 0);
        ++hits[tile.m()][tile.n()];
    }
    for (auto& row : hits)
        for (int count : row) assert(count == 1);
}
