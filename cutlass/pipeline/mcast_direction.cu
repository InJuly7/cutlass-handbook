/* demo-meta
{
  "id": "cutlass.pipeline.mcast_direction",
  "learned": false,
  "title": "cutlass::McastDirection · 选择参与同步的行和列",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::McastDirection": "用行、列或二者的并集选择 TMA 多播的同步范围."
  },
  "knowledge_points": [
    "对相同的 cluster 和 CTA 核对行、列及并集对应的到达位掩码, 确认交叉位置只占一位."
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/pipeline/sm100_pipeline.hpp>

__global__ void verify() {
    using Direction = cutlass::McastDirection;
    auto cluster = cute::make_shape(cute::_2{}, cute::_2{}, cute::_1{});
    auto atom = cute::make_shape(cute::_1{}, cute::_1{}, cute::_1{});
    auto cta = dim3(1, 0, 0);
    auto row = cutlass::detail::calculate_multicast_mask<Direction::kRow>(cluster, atom, cta);
    auto col = cutlass::detail::calculate_multicast_mask<Direction::kCol>(cluster, atom, cta);
    auto both = cutlass::detail::calculate_multicast_mask<Direction::kRowCol>(cluster, atom, cta);
    assert(row == 0b1010 && col == 0b0011);
    assert((row & col) == 0b0010 && both == (row | col));
}

int main() {
    verify<<<1, 32>>>();
    auto result = cudaDeviceSynchronize();
    assert(result == cudaSuccess);
}
