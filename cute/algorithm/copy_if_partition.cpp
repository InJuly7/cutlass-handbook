/* demo-meta
{
  "id": "cute.algorithm.copy_if_partition",
  "learned": false,
  "title": "copy_if · 按原坐标过滤分片",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "primitives": {
    "copy_if": "用坐标生成的布尔张量限制局部分片的复制范围"
  },
  "knowledge_points": [
    "tiled_divide 和 local_partition 让线程 t 负责 t 与 t+2",
    "make_identity_tensor 提供元素坐标, get<0> 取出下标生成谓词, copy_if 保持越界位置的哨兵值"
  ],
  "prerequisites": [
    "cute.algorithm.copy_if",
    "cute.tensor.tiled_divide",
    "cute.tensor.local_partition"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    int src[] = {1, 2, 3, 4, 5, 6, 7, 8};
    int dst[8]{};
    auto shape = make_shape(_8{});
    auto tile = make_shape(_4{});
    auto a = tiled_divide(make_tensor(src + 0, shape), tile);
    auto b = tiled_divide(make_tensor(dst + 0, shape), tile);
    auto ids = tiled_divide(make_identity_tensor(shape), tile);
    auto threads = make_layout(make_shape(_2{}));
    for (int t = 0; t < 2; ++t) {
        auto x = local_partition(a(make_coord(_), 1), threads, t);
        auto y = local_partition(b(make_coord(_), 1), threads, t);
        auto pos = local_partition(ids(make_coord(_), 1), threads, t);
        auto mask = make_tensor<bool>(make_shape(_2{}));
        for (int i = 0; i < 2; ++i)
            mask(i) = get<0>(pos(i)) < 7;
        copy_if(mask, x, y);
    }
    for (int i = 0; i < 8; ++i)
        assert(dst[i] == (i >= 4 && i < 7 ? src[i] : 0));
}
