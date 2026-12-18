/* demo-meta
{
  "id": "cute.algorithm.split_kv_combine",
  "learned": false,
  "title": "组合 · 按 log-sum-exp 合并独立的 KV 分片",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "每个分片保存已归一化的局部输出和局部 log-sum-exp. 合并时按分片分母占全局分母的比例加权.",
    "验证空分片权重为零. 全部位置被遮蔽的行输出为零, log-sum-exp 为负无穷."
  ],
  "prerequisites": [
    "cute.algorithm.online_attention",
    "cute.tensor.local_tile",
    "cute.algorithm.fill"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <limits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr double empty = -std::numeric_limits<double>::infinity();
    constexpr double scores[] = {-2.0, 1.0, 4.0, 5.0};
    constexpr double values[][2] = {{4.0, -1.0}, {2.0, 1.0}, {-5.0, 7.0}, {8.0, 2.0}};
    auto partial = make_tensor<double>(make_shape(_2{}, _2{}, _3{}));
    auto lse = make_tensor<double>(make_shape(_2{}, _3{}));
    auto output = make_tensor<double>(make_shape(_2{}, _2{}));
    auto merged_lse = make_tensor<double>(make_shape(_2{}));
    fill(lse, empty);
    fill(partial, std::numeric_limits<double>::quiet_NaN());
    clear(output);
    fill(merged_lse, empty);

    for (int split = 0; split < 2; ++split) {
        int first = split * 2;
        double sum = 0.0;
        double accum[2]{};
        for (int i = first; i < first + 2; ++i) {
            double weight = std::exp(scores[i]);
            sum += weight;
            for (int col = 0; col < 2; ++col) accum[col] += weight * values[i][col];
        }
        lse(0, split) = std::log(sum);
        for (int col = 0; col < 2; ++col) partial(0, col, split) = accum[col] / sum;
    }

    for (int row = 0; row < 2; ++row) {
        double max_lse = empty;
        for (int split = 0; split < 3; ++split) max_lse = std::fmax(max_lse, lse(row, split));
        if (max_lse == empty) continue;
        double sum = 0.0;
        for (int split = 0; split < 3; ++split) {
            if (lse(row, split) == empty) continue;
            double weight = std::exp(lse(row, split) - max_lse);
            sum += weight;
            for (int col = 0; col < 2; ++col) output(row, col) += weight * partial(row, col, split);
        }
        merged_lse(row) = max_lse + std::log(sum);
        for (int col = 0; col < 2; ++col) output(row, col) /= sum;
    }

    double sum = 0.0;
    double expected[2]{};
    for (int i = 0; i < 4; ++i) {
        double weight = std::exp(scores[i]);
        sum += weight;
        for (int col = 0; col < 2; ++col) expected[col] += weight * values[i][col];
    }
    assert(std::abs(merged_lse(0) - std::log(sum)) < 1e-12);
    assert(merged_lse(1) == empty);
    for (int col = 0; col < 2; ++col) {
        assert(std::abs(output(0, col) - expected[col] / sum) < 1e-12);
        assert(output(1, col) == 0.0);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
