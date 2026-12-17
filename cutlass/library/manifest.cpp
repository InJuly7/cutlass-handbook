/* demo-meta
{
  "id": "cutlass.library.manifest",
  "learned": false,
  "title": "cutlass::library::Manifest · 查询运行期操作注册表",
  "standard": "c++17",
  "section": "cutlass/library",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::library::Manifest": "保存 CUTLASS Library 中已注册的操作, 提供遍历与释放接口."
  },
  "knowledge_points": [
    "为一个刚创建的空注册表预留空间, 检查操作视图及释放返回值."
  ],
  "prerequisites": [
    "cutlass.gemm.status"
  ]
}
*/
#include <cassert>
#include <cutlass/library/manifest.h>

int main() {
    cutlass::library::Manifest registry;
    registry.reserve(4);
    assert(registry.operations().empty());
    assert(registry.operations().capacity() >= 4);
    auto status = registry.release();
    assert(status == cutlass::Status::kSuccess);
    assert(registry.operations().empty());
}
