/* demo-meta
{
  "id": "cute.tensor.make_tensor",
  "learned": false,
  "title": "make_tensor - 视图, 自有存储和别名",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_tensor": "用指针和布局创建借用原存储的视图, 用显式元素类型和静态形状可以创建自有存储"
  },
  "knowledge_points": [
    "指针加布局创建视图. 写 view(1,2) 会修改 data[5]. 显式给出类型可另建独立存储.",
    "同一个指针配两种布局, a(1,2) 和 b(2,1) 指向同一元素.",
    "还可以直接传入指针, 形状和步长. 行步长来自运行时整数, 列步长固定为 1."
  ],
  "prerequisites": [
    "cute.layout.gen_row_major",
    "cute.layout.gen_col_major"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    {
        {
            int data[6]{};
            auto shape = make_shape(_2{}, _3{});
            auto layout = make_layout(shape, make_stride(_3{}, _1{}));
            auto view = make_tensor(data + 0, layout);
            auto owned = make_tensor<int>(shape);
            view(1, 2) = 42;
            owned(1, 2) = 7;
            assert(data[5] == 42);
            assert(view(1, 2) == 42 && owned(1, 2) == 7);
        }
        {
            int data[] = {0, 1, 2, 3, 4, 5};
            auto row = make_layout(make_shape(_2{}, _3{}), GenRowMajor{});
            auto col = make_layout(make_shape(_3{}, _2{}), GenColMajor{});
            auto a = make_tensor(data + 0, row);
            auto b = make_tensor(data + 0, col);
            assert(row(1, 2) == 5 && col(2, 1) == 5);
            b(2, 1) = 42;
            assert(a(1, 2) == 42);
        }
    }
    {
        int values[8]{};
        int ld = 5;
        auto view = make_tensor(values + 0, make_shape(2, 3), make_stride(ld, _1{}));
        view(1, 2) = 7;
        assert(values[7] == 7);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
