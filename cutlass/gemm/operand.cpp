/* demo-meta
{
  "id": "cutlass.gemm.operand",
  "learned": false,
  "title": "Operand · 按 A、B、C、D 标记 GEMM 的角色",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "Operand": "按 A、B、C、D 标记 GEMM 的角色"
  },
  "knowledge_points": [
    "在编译期分别选择左乘数、右乘数、输入累加矩阵和输出矩阵的形状。"
  ],
  "prerequisites": []
}
*/
#include <cutlass/gemm/gemm_enumerated_types.h>

template<cutlass::gemm::Operand Which>
constexpr int rows(int m, int k) {
    return Which == cutlass::gemm::Operand::kB ? k : m;
}

template<cutlass::gemm::Operand Which>
constexpr int columns(int n, int k) {
    return Which == cutlass::gemm::Operand::kA ? k : n;
}

int main() {
    using Which = cutlass::gemm::Operand;
    static_assert(rows<Which::kA>(8, 16) == 8 && columns<Which::kA>(32, 16) == 16);
    static_assert(rows<Which::kB>(8, 16) == 16 && columns<Which::kB>(32, 16) == 32);
    static_assert(rows<Which::kC>(8, 16) == 8 && columns<Which::kC>(32, 16) == 32);
    static_assert(rows<Which::kD>(8, 16) == 8 && columns<Which::kD>(32, 16) == 32);
}
