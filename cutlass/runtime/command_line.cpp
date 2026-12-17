/* demo-meta
{
  "id": "cutlass.runtime.command_line",
  "learned": false,
  "title": "CommandLine · 读取命令行参数",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "CommandLine": "将 --名称=值 的选项解析成可按名称读取的参数."
  },
  "knowledge_points": [
    "用数组构造两个选项, 将数字字符串读成整数."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/util/command_line.h>

using namespace cute;

int main() {
    char const* argv[] = {"probe", "--tiles=7", "--verbose"};
    cutlass::CommandLine args(3, argv);
    int tiles = 0;
    args.get_cmd_line_argument("tiles", tiles);
    assert(tiles == 7 && args.check_cmd_line_flag("verbose"));
}
