/* demo-meta
{
  "id": "cutlass.transform.vector_iterator_fragment",
  "learned": false,
  "title": "VectorIterator::Fragment · 向量输入迭代器的线程片段类型",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "VectorIterator::Fragment": "向量输入迭代器的线程片段类型。"
  },
  "knowledge_points": [
    "在 8×32 tile 中改变向量访问宽度，核对片段仍有八个 FP32 元素。将连续轴扩大到 64 后，片段有十六个元素。"
  ],
  "prerequisites": [
    "cutlass.transform.vector_iterator",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/gemm.h>
#include <cutlass/arch/memory.h>
#include <cutlass/matrix_shape.h>
#include <cutlass/tensor_view.h>
#include <cutlass/transform/threadblock/predicated_vector_access_iterator.h>
#include <cutlass/transform/threadblock/vector_iterator.h>

template<int Columns, int Width, int Elements>
constexpr void check_fragment() {
    using Tile = cutlass::MatrixShape<8, Columns>;
    using Row = cutlass::layout::RowMajor;
    using Access = cutlass::transform::threadblock::PredicatedVectorAccessIterator<Tile, Tile, float, Row, Width>;
    using VectorIterator = cutlass::transform::threadblock::VectorIterator<Access>;
    static_assert(std::is_same_v<typename VectorIterator::Fragment, cutlass::Array<float, Elements>>);
    static_assert(Elements == Width * Access::kIterations);
}

int main() {
    check_fragment<32, 2, 8>();
    check_fragment<32, 4, 8>();
    check_fragment<64, 4, 16>();
}
