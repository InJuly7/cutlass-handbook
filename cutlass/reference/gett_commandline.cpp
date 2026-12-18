/* demo-meta
{
  "id": "cutlass.reference.gett_commandline",
  "learned": false,
  "title": "GettCommandLine · 从轴名解析 GETT 问题",
  "standard": "c++17",
  "section": "cutlass/reference",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "GettCommandLine": "parse 从 A、B、C 的轴名交集区分行、列、归约及批次轴. 按各操作数的轴顺序计算连续步长."
  },
  "knowledge_points": [
    "为 A 指定 m,k,l, 为 B 指定 n,k,l, 为 C 指定 m,n,l. 核对四类轴的长度与三个张量的步长.",
    "print_usage 输出四类选项的说明。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <sstream>
#include <string>
#include <cutlass/util/gett_commandline.hpp>

int main() {
    std::ostringstream help;
    auto* previous = std::cout.rdbuf(help.rdbuf());
    cutlass::GettCommandLine::print_usage();
    std::cout.rdbuf(previous);
    for (const char* option : {"--modeA", "--modeB", "--modeC", "--extents"})
        assert(help.str().find(option) != std::string::npos);
    const char* arguments[]{
        "gett", "--modeA=m,k,l", "--modeB=n,k,l", "--modeC=m,n,l",
        "--extents=m:2,n:3,k:4,l:5"
    };
    const auto problem = cutlass::GettCommandLine::parse(5, arguments);
    assert(problem.M.size() == 1 && problem.M[0] == 2);
    assert(problem.N.size() == 1 && problem.N[0] == 3);
    assert(problem.K.size() == 1 && problem.K[0] == 4);
    assert(problem.L.size() == 1 && problem.L[0] == 5);
    assert(problem.ldAm[0] == 1 && problem.ldAk[0] == 2 && problem.ldAl[0] == 8);
    assert(problem.ldBn[0] == 1 && problem.ldBk[0] == 3 && problem.ldBl[0] == 12);
    assert(problem.ldCm[0] == 1 && problem.ldCn[0] == 2 && problem.ldCl[0] == 6);
}
