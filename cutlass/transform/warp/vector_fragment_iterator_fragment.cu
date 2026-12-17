/* demo-meta
{
  "id": "cutlass.transform.warp.vector_fragment_iterator_fragment",
  "learned": false,
  "title": "VectorFragmentIterator::Fragment · warp 尺度向量的一次读取片段",
  "standard": "c++17",
  "section": "cutlass/transform/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "VectorFragmentIterator::Fragment": "warp 尺度向量的一次读取片段。"
  },
  "knowledge_points": [
    "核对 FP32 尺度向量的单次片段有四个元素，完整输入有十六个。"
  ],
  "prerequisites": [
    "cutlass.transform.warp.vector_fragment_iterator",
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/gemm.h>
#include <cutlass/layout/pitch_linear.h>
#include <cutlass/transform/warp/vector_fragment_iterator.h>

int main() {
    using VectorFragmentIterator = cutlass::transform::warp::VectorFragmentIterator<
        cutlass::layout::PitchLinearShape<16, 1>, float, cutlass::layout::PitchLinear,
        cutlass::gemm::GemmShape<8, 8, 16>, 2>;
    static_assert(std::is_same_v<VectorFragmentIterator::Fragment, cutlass::Array<float, 4>>);
    static_assert(VectorFragmentIterator::ThreadblockFragment::kElements == 16);
}
