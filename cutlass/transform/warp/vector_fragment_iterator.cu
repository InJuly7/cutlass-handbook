/* demo-meta
{
  "id": "cutlass.transform.warp.vector_fragment_iterator",
  "learned": false,
  "title": "VectorFragmentIterator · 从线程块向量片段中切出连续的 warp 输入切片",
  "standard": "c++17",
  "section": "cutlass/transform/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "VectorFragmentIterator": "从线程块向量片段中切出连续的 warp 输入切片"
  },
  "knowledge_points": [
    "核对 16 个值依次以 4 个元素一组读出，并验证最后一组后回到首组。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.layout.pitch_linear_layout",
    "cutlass.layout.pitch_linear_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/layout/pitch_linear.h>
#include <cutlass/transform/warp/vector_fragment_iterator.h>

int main() {
    using Iterator = cutlass::transform::warp::VectorFragmentIterator<
        cutlass::layout::PitchLinearShape<16, 1>, float, cutlass::layout::PitchLinear,
        cutlass::gemm::GemmShape<8, 8, 16>, 2>;
    Iterator::ThreadblockFragment input{};
    for (int i = 0; i < 16; ++i) input[i] = float(i + 10);
    Iterator iterator(input);
    for (int group = 0; group < 5; ++group) {
        Iterator::Fragment fragment{};
        iterator.load(fragment);
        for (int i = 0; i < 4; ++i) assert(fragment[i] == float(10 + 4 * (group % 4) + i));
        ++iterator;
    }
}
