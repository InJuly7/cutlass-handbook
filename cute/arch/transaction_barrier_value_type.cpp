/* demo-meta
{
  "id": "cute.arch.transaction_barrier_value_type",
  "learned": false,
  "title": "ClusterTransactionBarrier::ValueType - 读取共享内存屏障的存储类型",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "ClusterTransactionBarrier::ValueType": "读取共享内存屏障的存储类型"
  },
  "knowledge_points": [
    "事务屏障的 ValueType 为 64 位无符号整数, 可用原始共享内存保存屏障."
  ],
  "prerequisites": [
    "cute.arch.transaction_barrier"
  ]
}
*/
#include <type_traits>
#include <cstdint>
#include <cutlass/arch/barrier.h>
int main() {
    using ClusterTransactionBarrier = cutlass::arch::ClusterTransactionBarrier;
    static_assert(std::is_same_v<ClusterTransactionBarrier::ValueType, uint64_t>);
}
