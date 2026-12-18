/* demo-meta
{
  "id": "cute.algorithm.online_attention",
  "learned": false,
  "title": "组合 · 分块计算注意力并重标定旧输出",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "依次处理两个 K/V tile. 第二个 tile 抬高最大分数时, 按相同尺度更新旧分母和旧输出.",
    "最后的输出和 log-sum-exp 与直接逐元素参考实现一致."
  ],
  "prerequisites": [
    "cute.algorithm.gemm",
    "cute.algorithm.clear",
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <limits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr float query[] = {2.f, -1.f};
    constexpr float keys[][2] = {{0.f, 1.f}, {1.f, 1.f}, {1.f, -1.f}, {3.f, 0.f}};
    constexpr float values[][2] = {{2.f, -2.f}, {1.f, 5.f}, {-6.f, 4.f}, {7.f, 3.f}};
    auto q = make_tensor<float>(make_shape(_1{}, _2{}));
    auto k = make_tensor<float>(make_shape(_2{}, _2{}));
    auto v = make_tensor<float>(make_shape(_2{}, _2{}));
    auto s = make_tensor<float>(make_shape(_1{}, _2{}));
    auto output = make_tensor<float>(make_shape(_1{}, _2{}));
    clear(output);
    q(0, 0) = query[0];
    q(0, 1) = query[1];

    float row_max = -std::numeric_limits<float>::infinity();
    float row_sum = 0.f;
    for (int tile = 0; tile < 2; ++tile) {
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                k(i, j) = keys[2 * tile + i][j];
                v(j, i) = values[2 * tile + i][j];
            }
        clear(s);
        gemm(q, k, s);
        float next_max = std::fmax(row_max, std::fmax(s(0, 0), s(0, 1)));
        float old_scale = std::exp(row_max - next_max);
        row_sum *= old_scale;
        for (int i = 0; i < 2; ++i) {
            output(0, i) *= old_scale;
            s(0, i) = std::exp(s(0, i) - next_max);
            row_sum += s(0, i);
        }
        gemm(s, v, output);
        row_max = next_max;
        assert(row_max == (tile == 0 ? 1.f : 6.f));
    }

    double reference[2] = {};
    double denominator = 0.0;
    for (int i = 0; i < 4; ++i) {
        double weight = std::exp(double(query[0] * keys[i][0] + query[1] * keys[i][1]));
        denominator += weight;
        for (int j = 0; j < 2; ++j) reference[j] += weight * values[i][j];
    }
    assert(std::abs(row_max + std::log(row_sum) - std::log(denominator)) < 1e-6);
    for (int i = 0; i < 2; ++i)
        assert(std::abs(output(0, i) / row_sum - reference[i] / denominator) < 1e-6);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
