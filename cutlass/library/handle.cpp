/* demo-meta
{
  "id": "cutlass.library.handle",
  "learned": false,
  "title": "cutlass::library::Handle · 持有流与设备工作区",
  "standard": "c++17",
  "section": "cutlass/library",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::library::Handle": "保留 CUTLASS Library 运行期调度需要的设备、CUDA 流和设备工作区."
  },
  "knowledge_points": [
    "传入显式 CUDA 流和 4096 字节工作区, 检查流句柄与工作区指针的设备地址空间."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/library/handle.h>

int main() {
    cudaStream_t stream{};
    auto created = cudaStreamCreate(&stream);
    assert(created == cudaSuccess);
    {
        cutlass::library::Handle handle(stream, 4096);
        assert(handle.get_stream() == stream);
        cudaPointerAttributes attr{};
        auto queried = cudaPointerGetAttributes(&attr, handle.get_workspace());
        assert(queried == cudaSuccess && attr.type == cudaMemoryTypeDevice);
        assert(handle.get_workspace() != nullptr);
    }
    auto destroyed = cudaStreamDestroy(stream);
    assert(destroyed == cudaSuccess);
}
