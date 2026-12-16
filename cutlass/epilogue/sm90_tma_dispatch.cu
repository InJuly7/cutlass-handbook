/* demo-meta
{
  "id": "cutlass.epilogue.sm90_tma_dispatch",
  "learned": false,
  "title": "Sm90TmaWarpSpecialized · 设定尾处理的 C/D stage",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Sm90TmaWarpSpecialized": "以类型参数指定尾处理阶段数、片段宽度、共享存储复用及写回时机."
  },
  "knowledge_points": [
    "把 D 从两级改为一级. 对比两种策略暴露的阶段数以及保持相同的片段宽度."
  ],
  "prerequisites": []
}
*/
#include <cutlass/epilogue/dispatch_policy.hpp>

int main() {
    using Two = cutlass::epilogue::Sm90TmaWarpSpecialized<1, 2, 8, false, false>;
    using One = cutlass::epilogue::Sm90TmaWarpSpecialized<1, 1, 8, false, false>;
    static_assert(Two::StagesC == One::StagesC && One::StagesC == 1);
    static_assert(Two::StagesD == 2 && One::StagesD == 1);
    static_assert(Two::FragmentSize == One::FragmentSize && One::FragmentSize == 8);
    static_assert(!One::ReuseSmemC && !One::DelayTmaStore);
}
