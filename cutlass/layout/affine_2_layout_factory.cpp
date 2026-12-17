/* demo-meta
{
  "id": "cutlass.layout.affine_2_layout_factory",
  "learned": false,
  "title": "Affine2Layout_Factory · 由轴间隔生成二维仿射布局",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Affine2Layout_Factory": "根据行主序或列主序公式，把两个轴的间隔和矩阵尺寸转换成布局步长。"
  },
  "knowledge_points": [
    "固定 3×5 矩阵和间隔 (2,3)，核对行主序 (30,3)、列主序 (2,18) 和所有坐标的偏移。"
  ],
  "prerequisites": [
    "cutlass.layout.affine_rank_2_row_major",
    "cutlass.layout.affine_rank_2_column_major"
  ]
}
*/
#include <cassert>
#include <cutlass/layout/matrix.h>

int main() {
    using Row = cutlass::layout::AffineRank2RowMajor;
    using Column = cutlass::layout::AffineRank2ColumnMajor;
    using cutlass::layout::Affine2Layout_Factory;
    const cutlass::MatrixCoord extent{3, 5};
    const auto row = Affine2Layout_Factory<Row>::layout_factory(extent, {{2, 3}});
    const auto column = Affine2Layout_Factory<Column>::layout_factory(extent, {{2, 3}});
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 5; ++c) {
            const cutlass::MatrixCoord coord{r, c};
            assert(row(coord) == r * 30 + c * 3);
            assert(column(coord) == r * 2 + c * 18);
        }
    }
}
