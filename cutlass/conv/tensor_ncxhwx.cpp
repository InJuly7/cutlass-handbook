/* demo-meta
{
  "id": "cutlass.conv.tensor_ncxhwx",
  "learned": false,
  "title": "TensorNCxHWx · 交错存储卷积激活的通道",
  "standard": "c++17",
  "section": "cutlass/conv",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TensorNCxHWx": "输入坐标按 N、H、W、C 给出. 将 C 拆成组号和组内通道, 按 N、通道组、H、W、组内通道存储."
  },
  "knowledge_points": [
    "用 packed 核对每个坐标的偏移并验证完整覆盖. 再用显式步长检查通道跨组和含填充的偏移."
  ],
  "prerequisites": [
    "cutlass.conv.tensor4d_coord"
  ]
}
*/
#include <array>
#include <cassert>
#include <cutlass/layout/tensor.h>

int main() {
    using Layout = cutlass::layout::TensorNCxHWx<32>;
    const cutlass::Tensor4DCoord extent{2, 2, 3, 64};
    const Layout contiguous = Layout::packed(extent);
    std::array<bool, 2 * 2 * 3 * 64> occupied{};
    for (int n = 0; n < 2; ++n)
        for (int h = 0; h < 2; ++h)
            for (int w = 0; w < 3; ++w)
                for (int c = 0; c < 64; ++c) {
                    const auto at = contiguous({n, h, w, c});
                    const int expected = ((((n * 2 + c / 32) * 2 + h) * 3 + w) * 32 + c % 32);
                    assert(at == expected && !occupied[at]);
                    occupied[at] = true;
                }
    for (bool slot : occupied) assert(slot);
    const Layout padded{128, 256, 576};
    assert(padded({0, 0, 0, 31}) == 31);
    assert(padded({0, 0, 0, 32}) == 256);
    assert(padded({1, 1, 2, 33}) == 1025);
}
