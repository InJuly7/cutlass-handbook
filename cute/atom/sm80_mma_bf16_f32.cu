/* demo-meta
{
  "id": "cute.atom.sm80_mma_bf16_f32",
  "learned": false,
  "title": "SM80_16x8x16_F16F16F16F16_TN · warp 级 mma.sync设备验证",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM80_16x8x16_F16F16F16F16_TN": "warp 级 mma.sync，通过类型选择 tile 形状及输入和累加格式。"
  },
  "knowledge_points": [
    "每项输入都为 0.25. 从 4096.25 开始, 两次 K=16 的乘加分别得到 4097.25 和 4098.25, 保留 FP32 小数."
  ],
  "prerequisites": [
    "cute.atom.mma_accumulate",
    "cute.tensor.value_type",
    "cutlass.numeric.bf16",
    "cute.atom.sm80_mma_f16_f32"
  ],
  "continuation_of": "cute.atom.sm80_mma_f16_f32"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    using Input = cutlass::bfloat16_t;
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{});
    auto thread = mma.get_slice(threadIdx.x);
    auto a = thread.partition_fragment_A(make_tensor<Input>(make_shape(_16{}, _16{})));
    auto b = thread.partition_fragment_B(make_tensor<Input>(make_shape(_8{}, _16{})));
    auto c = thread.partition_fragment_C(make_tensor<float>(make_shape(_16{}, _8{})));
    static_assert(std::is_same_v<typename decltype(c)::value_type, float>);
    fill(a, Input(0.25f));
    fill(b, Input(0.25f));
    fill(c, 4096.25f);
    gemm(mma, c, a, b, c);
    for (int i = 0; i < size(c); ++i) assert(c(i) == 4097.25f);
    gemm(mma, c, a, b, c);
    for (int i = 0; i < size(c); ++i) assert(c(i) == 4098.25f);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
