/* demo-meta
{
  "id": "cute.atom.sm80_mma",
  "learned": false,
  "title": "SM80_16x8x16_F16F16F16F16_TN - warp 级 mma.sync指令家族",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "SM80_16x8x16_F16F16F16F16_TN": "warp 级 mma.sync, 通过类型选择 tile 形状及输入和累加格式."
  },
  "knowledge_points": [
    "名称中的 16x8x16 对应 M,N,K. 本例只检查操作类型, 不执行设备指令.",
    "指令类型的形状或数据格式变化属于同一指令家族. 后续设备实验验证代表性用法."
  ],
  "prerequisites": [
    "cutlass.numeric.half_t"
  ],
  "variants": [
    "SM80_16x8x16_F32F16F16F32_TN", "SM80_16x8x16_F32BF16BF16F32_TN",
    "SM75_16x8x8_F32F16F16F32_TN", "SM75_8x8x16_S32S8S8S32_TN",
    "SM80_16x8x16_S32S8S8S32_TN", "SM80_16x8x16_S32S8U8S32_TN",
    "SM80_16x8x16_S32U8S8S32_TN", "SM80_16x8x16_S32U8U8S32_TN",
    "SM80_16x8x32_S32S4S4S32_TN", "SM80_16x8x32_S32S4U4S32_TN",
    "SM80_16x8x32_S32S8S8S32_TN", "SM80_16x8x32_S32S8U8S32_TN",
    "SM80_16x8x32_S32U4S4S32_TN", "SM80_16x8x32_S32U4U4S32_TN",
    "SM80_16x8x32_S32U8S8S32_TN", "SM80_16x8x32_S32U8U8S32_TN",
    "SM80_16x8x4_F32TF32TF32F32_TN", "SM80_16x8x64_S32S4S4S32_TN",
    "SM80_16x8x64_S32S4U4S32_TN", "SM80_16x8x64_S32U4S4S32_TN",
    "SM80_16x8x64_S32U4U4S32_TN", "SM80_16x8x8_F16F16F16F16_TN",
    "SM80_16x8x8_F32BF16BF16F32_TN", "SM80_16x8x8_F32F16F16F32_TN",
    "SM80_16x8x8_F32TF32TF32F32_TN", "SM80_8x8x16_S32S8S8S32_TN",
    "SM80_8x8x16_S32S8U8S32_TN", "SM80_8x8x16_S32U8S8S32_TN",
    "SM80_8x8x16_S32U8U8S32_TN", "SM80_8x8x32_S32S4S4S32_TN",
    "SM80_8x8x32_S32S4U4S32_TN", "SM80_8x8x32_S32U4S4S32_TN",
    "SM80_8x8x32_S32U4U4S32_TN", "SM80_8x8x4_F64F64F64F64_TN",
    "SM89_16x8x32_F32E4M3E4M3F32_TN", "SM89_16x8x32_F32E4M3E5M2F32_TN",
    "SM89_16x8x32_F32E5M2E4M3F32_TN", "SM89_16x8x32_F32E5M2E5M2F32_TN"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

int main() {
    using Op = SM80_16x8x16_F16F16F16F16_TN;
    static_assert(std::is_empty_v<Op>);
}
