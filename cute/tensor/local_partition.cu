/* demo-meta
{
  "id": "cute.tensor.local_partition",
  "learned": false,
  "title": "local_partition - 按线程编号选取元素",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "local_partition": "根据线程布局和线程编号取出该线程负责的元素视图"
  },
  "knowledge_points": [
    "两个线程交替取值. 编号 0 得到 0,2,4,6, 编号 1 得到 1,3,5,7. 划分不搬运数据.",
    "投影 Step<_1,X> 将二维线程网格的列轴忽略. 同一行的线程取得相同的一维视图."
  ],
  "prerequisites": [
    "cute.tensor.make_identity_tensor",
    "cute.tensor.step"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    {
        auto ids = make_identity_tensor(make_shape(_8{}));
        auto threads = make_layout(make_shape(_2{}));
        for (int t = 0; t < 2; ++t) {
            auto part = local_partition(ids, threads, t);
            static_assert(size(part) == 4);
            for (int i = 0; i < 4; ++i)
                assert(get<0>(part(i)) == t + 2 * i);
        }
    }
    {
        auto ids = make_identity_tensor(make_shape(_8{}));
        auto threads = make_layout(make_shape(_2{}, _2{}));
        auto a = local_partition(ids, threads, 0, Step<_1, X>{});
        auto b = local_partition(ids, threads, 2, Step<_1, X>{});
        auto c = local_partition(ids, threads, 1, Step<_1, X>{});
        assert(a(1) == b(1));
        assert(get<0>(a(1)) == 2 && get<0>(c(1)) == 3);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
