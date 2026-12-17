/* demo-meta
{
  "id": "cutlass.library.initialize_all",
  "learned": false,
  "title": "cutlass::library::initialize_all · 注册构建时生成的操作",
  "standard": "c++17",
  "section": "cutlass/library",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::library::initialize_all": "将当前 Library 构建配置启用的操作加入 Manifest."
  },
  "knowledge_points": [
    "对生成了至少一个 kernel 的 Library 调用注册入口, 核对操作列表由空变为非空."
  ],
  "prerequisites": [
    "cutlass.library.manifest"
  ]
}
*/
#include <cassert>
#include <cutlass/library/manifest.h>

int main() {
    cutlass::library::Manifest registry;
    assert(registry.operations().empty());
    cutlass::library::initialize_all(registry);
    assert(!registry.operations().empty());
}
