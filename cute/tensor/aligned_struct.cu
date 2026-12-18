/* demo-meta
{
  "id": "cute.tensor.aligned_struct",
  "learned": false,
  "title": "aligned_struct - 为自定义缓冲区声明起始对齐",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "aligned_struct": "作为共享存储结构的基类, 提供要求的字节对齐."
  },
  "knowledge_points": [
    "验证 16 和 128 字节对齐, 并检查结构数组的每个元素保持 128 字节对齐."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cstdint>
#include <cute/container/alignment.hpp>

struct ShortBuffer : cute::aligned_struct<16> {
    char payload[20];
};
struct TileBuffer : cute::aligned_struct<128> {
    char payload[20];
};

__global__ void probe() {
    static_assert(alignof(ShortBuffer) == 16);
    static_assert(alignof(TileBuffer) == 128);
    TileBuffer tiles[2]{};
    for (auto const& tile : tiles)
        assert(reinterpret_cast<std::uintptr_t>(&tile) % 128 == 0);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
