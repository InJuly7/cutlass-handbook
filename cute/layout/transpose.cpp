/* demo-meta
{
  "id": "cute.layout.transpose",
  "learned": false,
  "title": "交换步长得到转置视图",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "tags": [
    "lei",
    "transpose"
  ],
  "knowledge_points": [
    "make_shape 给出各轴长度, make_layout 用 GenRowMajor 或 GenColMajor 确定连续轴",
    "make_tensor 复用同一块内存, 验证写入别名"
  ],
  "prerequisites": [],
  "references": [
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L708-L713"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    int data[] = {0, 1, 2, 3, 4, 5};
    auto row = make_layout(make_shape(_2{}, _3{}), GenRowMajor{});
    auto col = make_layout(make_shape(_3{}, _2{}), GenColMajor{});
    auto a = make_tensor(data + 0, row);
    auto b = make_tensor(data + 0, col);
    // 同一个偏移量 1*3+2 = 2+1*3.
    assert(row(1, 2) == 5 && col(2, 1) == 5);
    b(2, 1) = 42;
    assert(a(1, 2) == 42);
}
