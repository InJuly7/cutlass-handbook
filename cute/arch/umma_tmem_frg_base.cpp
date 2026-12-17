/* demo-meta
{
  "id": "cute.arch.umma_tmem_frg_base",
  "learned": false,
  "title": "UMMA::tmem_frg_base · 识别 Tensor Memory 片段类型",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "UMMA::tmem_frg_base": "通过公共基类判断片段是否描述 Tensor Memory 的操作数"
  },
  "knowledge_points": [
    "单 SM 的 TMEM 片段继承这个标记。共享内存操作数的描述符类型不继承该标记。"
  ],
  "prerequisites": [
    "cute.arch.umma_tmem_frg_1sm",
    "cute.arch.umma_smem_desc_tag"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using TensorMemory = UMMA::tmem_frg_1sm<cutlass::half_t>;
    using SharedMemory = UMMA::smem_desc<UMMA::Major::K>;
    static_assert(std::is_base_of_v<UMMA::tmem_frg_base, TensorMemory>);
    static_assert(!std::is_base_of_v<UMMA::tmem_frg_base, SharedMemory>);
}
