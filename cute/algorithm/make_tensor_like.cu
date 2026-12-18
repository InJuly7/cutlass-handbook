/* demo-meta
{
  "id": "cute.algorithm.make_tensor_like",
  "learned": false,
  "title": "make_tensor_like · 为带空位的视图创建紧凑副本",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_tensor_like": "按已有张量的形状和布局特征创建独立的紧凑存储"
  },
  "knowledge_points": [
    "原视图有 6 个元素但跨度为 7. 新张量有 6 个元素, 跨度也是 6. 复制后清空源不会影响目标.",
    "显式指定目标元素类型可以改变存储类型. 分配后仍需 copy 才写入转换后的值."
  ],
  "prerequisites": [
    "cute.algorithm.copy",
    "cute.layout.cosize",
    "cute.tensor.value_type",
    "cute.tensor.tensor_layout"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    {
        int storage[7]{};
        auto layout = make_layout(make_shape(_2{}, _3{}), make_stride(_4{}, _1{}));
        auto src = make_tensor(storage + 0, layout);
        auto tmp = make_tensor_like(src);
        static_assert(size(src) == size(tmp));
        static_assert(cosize(src.layout()) == 7);
        static_assert(cosize(tmp.layout()) == 6);
        fill(src, 8);
        copy(src, tmp);
        clear(src);
        assert(tmp(1, 2) == 8 && src(1, 2) == 0);
    }
    {
        auto src = make_tensor<int>(make_shape(_2{}));
        src(0) = 2;
        src(1) = -3;
        auto dst = make_tensor_like<float>(src);
        static_assert(std::is_same_v<decltype(dst)::value_type, float>);
        copy(src, dst);
        assert(dst(0) == 2.f && dst(1) == -3.f);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
