/* demo-meta
{
  "id": "cutlass.gemm.has_swap_ab",
  "learned": false,
  "title": "Has_SwapAB_v · 检查 GEMM 是否交换 A 和 B",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Has_SwapAB_v": "在内核分派中读取主循环类型的编译期 SwapAB 标志"
  },
  "knowledge_points": [
    "缺少标志和标志为 false 时都保留 M/N 顺序。标志为 true 时交换两个问题轴。"
  ],
  "prerequisites": [
    "cute.layout.make_shape",
    "cute.layout.size"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

using cutlass::gemm::kernel::detail::Has_SwapAB_v;

struct NoFlag {};
struct Preserve { static constexpr bool SwapAB = false; };
struct Swap { static constexpr bool SwapAB = true; };

template <class Mainloop>
constexpr auto problem_shape() {
    if constexpr (Has_SwapAB_v<Mainloop>) {
        return cute::make_shape(cute::_128{}, cute::_64{}, cute::_32{});
    } else {
        return cute::make_shape(cute::_64{}, cute::_128{}, cute::_32{});
    }
}

int main() {
    static_assert(cute::size<0>(problem_shape<NoFlag>()) == 64);
    static_assert(cute::size<0>(problem_shape<Preserve>()) == 64);
    static_assert(cute::size<0>(problem_shape<Swap>()) == 128);
    static_assert(cute::size<1>(problem_shape<Swap>()) == 64);
}
