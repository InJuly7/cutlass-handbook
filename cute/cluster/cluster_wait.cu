/* demo-meta
{
  "id": "cute.cluster.cluster_wait",
  "learned": false,
  "title": "cluster_wait · 等到已到达的集群屏障完成",
  "standard": "c++17",
  "section": "cute/cluster",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cluster_wait": "等待当前集群屏障到达阶段完成, 与同一轮的 arrive 配对."
  },
  "knowledge_points": [
    "此处核对函数签名. 执行时必须确保集群中所有参与线程都发出了到达信号."
  ],
  "prerequisites": [
    "cute.cluster.cluster_sync"
  ]
}
*/
#include <type_traits>
#include <cute/arch/cluster_sm90.hpp>

using namespace cute;

int main() {
    static_assert(std::is_same_v<decltype(cluster_wait()), void>);
}
