/* demo-meta
{
  "id": "cutlass.reference.unified_encode_int4b",
  "learned": false,
  "title": "cutlass::unified_encode_int4b · 重编码打包的 INT4 权重",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::unified_encode_int4b": "把正权重的低三位改成与对应负权重一致的查表索引，保留正负的符号位。"
  },
  "knowledge_points": [
    "检查 {1,-1,2,-2,7,-7,0,-8} 的每个半字节编码，输入仍保留原来的权重。"
  ],
  "prerequisites": [
    "cutlass.numeric.int4",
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
    using Int4 = cutlass::int4b_t;
    using Block = cutlass::Array<Int4, 8>;
    Block input{}, output{};
    int values[]{1, -1, 2, -2, 7, -7, 0, -8};
    for (int i = 0; i < 8; ++i)
        input[i] = Int4(values[i]);
    cutlass::DeviceAllocation<Block> src(1), dst(1);
    auto copied = cudaMemcpy(src.get(), &input, sizeof(Block), cudaMemcpyHostToDevice);
    assert(copied == cudaSuccess);
    bool encoded = cutlass::unified_encode_int4b(
        reinterpret_cast<Int4 const*>(src.get()), reinterpret_cast<Int4*>(dst.get()), 8);
    assert(encoded);
    Block unchanged{};
    auto downloaded = cudaMemcpy(&output, dst.get(), sizeof(Block), cudaMemcpyDeviceToHost);
    auto original = cudaMemcpy(&unchanged, src.get(), sizeof(Block), cudaMemcpyDeviceToHost);
    assert(downloaded == cudaSuccess && original == cudaSuccess);
    unsigned expected[]{7, 15, 6, 14, 1, 9, 0, 8};
    for (int i = 0; i < 8; ++i) {
        auto value = Int4(output[i]);
        assert(unsigned(value.storage) == expected[i]);
        assert(int(Int4(unchanged[i])) == values[i]);
    }
}
