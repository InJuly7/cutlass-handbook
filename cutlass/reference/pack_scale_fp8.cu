/* demo-meta
{
  "id": "cutlass.reference.pack_scale_fp8",
  "learned": false,
  "title": "cutlass::pack_scale_fp8 · 生成 INT4 反量化的 FP8 查表值",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::pack_scale_fp8": "把每个设备端缩放因子扩成 8 项查找表，输出元素是一组紧凑的 FP8 数值。"
  },
  "knowledge_points": [
    "INT4 使用 -8 至 -1 对应的查找表。检查 0.5 和 2.0 两个缩放因子的全部条目。"
  ],
  "prerequisites": [
    "cutlass.numeric.int4",
    "cute.arch.float_e4m3",
    "cutlass.numeric.array",
    "cutlass.runtime.device_allocation"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/util/mixed_dtype_utils.hpp>

int main() {
    using Fp8 = cutlass::float_e4m3_t;
    using Table = cutlass::Array<Fp8, 8>;
    Fp8 scales[]{Fp8(0.5f), Fp8(2.0f)};
    Table tables[2]{};
    cutlass::DeviceAllocation<Fp8> input(2);
    cutlass::DeviceAllocation<Table> output(2);
    auto copied = cudaMemcpy(input.get(), scales, sizeof(scales), cudaMemcpyHostToDevice);
    assert(copied == cudaSuccess);

    bool packed = cutlass::pack_scale_fp8<Fp8, cutlass::int4b_t>(input.get(), output.get(), 2);
    assert(packed);
    auto downloaded = cudaMemcpy(tables, output.get(), sizeof(tables), cudaMemcpyDeviceToHost);
    assert(downloaded == cudaSuccess);
    for (int group = 0; group < 2; ++group)
        for (int i = 0; i < 8; ++i)
            assert(float(tables[group][i]) == float(scales[group]) * float(i - 8));
}
