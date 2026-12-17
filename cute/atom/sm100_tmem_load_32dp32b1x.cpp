/* demo-meta
{
  "id": "cute.atom.sm100_tmem_load_32dp32b1x",
  "learned": false,
  "title": "SM100_TMEM_LOAD_32dp32b1x · 识别 32 数据通道 TMEM 加载的寄存器约定",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "SM100_TMEM_LOAD_32dp32b1x": "一个 warp 从 32 个 TMEM 数据通道各取一个 32 位值. 每个线程产生一个 32 位目的寄存器."
  },
  "knowledge_points": [
    "在主机检查源地址和每线程目的寄存器的类型及数量. 执行加载指令需要支持 TMEM 的设备."
  ],
  "prerequisites": ["cute.algorithm.copy"]
}
*/
#include <cstdint>
#include <type_traits>
#include <cute/arch/copy_sm100.hpp>

int main() {
    using Op = cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b1x;
    using Signature = void (*)(uint32_t const&, uint32_t&);
    static_assert(std::is_same_v<decltype(&Op::copy), Signature>);
}
