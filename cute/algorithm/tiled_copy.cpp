/* demo-meta
{
  "id": "cute.algorithm.tiled_copy",
  "learned": false,
  "title": "每个线程复制两个元素",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "tags": [
    "cutlass",
    "tiled_copy",
    "lei"
  ],
  "knowledge_points": [
    "make_tiled_copy 分别描述线程网格和每线程的值布局",
    "partition_S 与 partition_D 配对, make_fragment_like 分配临时片段"
  ],
  "prerequisites": [
    "cute.copy.tail"
  ],
  "references": [
    "https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/cute/tutorial/tiled_copy.cu#L101-L120",
    "https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/cute/tutorial/tiled_copy.cu#L196-L210",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy_vectorized.cu#L17-L22"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    int src[] = {1,2,3,4,5,6,7,8}, dst[8]{};
    auto shape = make_shape(_4{}, _2{});
    auto a = make_tensor(src + 0, shape);
    auto b = make_tensor(dst + 0, shape);
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>, int>{},
                                make_layout(make_shape(_2{}, _2{})),
                                make_layout(make_shape(_2{}, _1{})));
    for (int t = 0; t < 4; ++t) {
        auto thr = plan.get_thread_slice(t);
        auto x = thr.partition_S(a);
        auto y = thr.partition_D(b);
        auto frag = make_fragment_like(y);
        copy(plan, x, frag);
        assert(frag(0) == 2 * t + 1 && frag(1) == 2 * t + 2);
        copy(plan, frag, y);
    }
    for (int i = 0; i < 8; ++i) assert(dst[i] == src[i]);
}
