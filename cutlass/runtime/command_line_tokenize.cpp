/* demo-meta
{
  "id": "cutlass.runtime.command_line_tokenize",
  "learned": false,
  "title": "CommandLine::tokenize · 以指定分隔符拆分参数字符串",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "CommandLine::tokenize": "根据目标容器类型追加字段名，或追加键和值的配对。可分别指定字段分隔符和键值分隔符。"
  },
  "knowledge_points": [
    "拆分 128x64x32 及 m=128,n=64,k。核对追加行为及末项缺少值时的空字符串。"
  ],
  "prerequisites": [
    "cutlass.runtime.command_line"
  ]
}
*/
#include <cassert>
#include <string>
#include <utility>
#include <vector>
#include <cutlass/util/command_line.h>

int main() {
    std::vector<std::string> dimensions;
    cutlass::CommandLine::tokenize(dimensions, "128x64x32", 'x');
    assert((dimensions == std::vector<std::string>{"128", "64", "32"}));

    using Field = std::pair<std::string, std::string>;
    std::vector<Field> fields{{"batch", "2"}};
    cutlass::CommandLine::tokenize(fields, "m=128,n=64,k", ',', '=');
    assert((fields == std::vector<Field>{{"batch", "2"}, {"m", "128"}, {"n", "64"}, {"k", ""}}));
}
