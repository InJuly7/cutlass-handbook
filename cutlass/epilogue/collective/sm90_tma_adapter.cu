/* demo-meta
{
  "id": "cutlass.epilogue.collective.sm90_tma_adapter",
  "learned": false,
  "title": "Sm90TmaWarpSpecializedAdapter · 把普通尾处理接入 Hopper TMA 内核",
  "standard": "c++17",
  "section": "cutlass/epilogue/collective",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90TmaWarpSpecializedAdapter": "继承普通尾处理并补齐 TMA 内核要求的类型和接口，复用原来的共享存储类型。"
  },
  "knowledge_points": [
    "在编译期核对继承关系、TensorStorage 类型以及无需登记事务字节数的标志。"
  ],
  "prerequisites": [
    "cutlass.epilogue.collective.collective_epilogue"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/detail.hpp>

struct PlainEpilogue {
    struct Params {};
    struct SharedStorage { int flag; };
};

int main() {
    using Adapter = cutlass::epilogue::collective::detail::Sm90TmaWarpSpecializedAdapter<PlainEpilogue>;
    static_assert(std::is_base_of_v<PlainEpilogue, Adapter>);
    static_assert(std::is_same_v<Adapter::TensorStorage, PlainEpilogue::SharedStorage>);
    static_assert(!Adapter::RequiresTransactionBytes);
}
