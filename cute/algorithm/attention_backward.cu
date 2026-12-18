/* demo-meta
{
  "id": "cute.algorithm.attention_backward",
  "learned": false,
  "title": "组合 - 从 log-sum-exp 重算概率并求注意力梯度",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "从 QK 和前向 log-sum-exp 重算 P. 从输出和 dO 的内积求行校正项, 再得到 softmax 对 QK 的梯度.",
    "用 gemm 累加 dQ, dK, dV, 并以标量参考前向的中心差分逐项核对."
  ],
  "prerequisites": [
    "cute.algorithm.online_attention",
    "cute.tensor.data",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr double scale = 0.5;
    double q_data[2] = {2.0, -1.0};
    double k_data[6] = {-1.0, 2.0, 0.0, 1.0, 3.0, -2.0};
    double v_data[6] = {3.0, 2.0, 1.0, -1.0, 4.0, -5.0};
    constexpr double dout[2] = {0.75, -0.5};

    auto q = make_tensor(q_data + 0, make_shape(_1{}, _2{}));
    auto k = make_tensor(k_data + 0, make_layout(make_shape(_3{}, _2{}), make_stride(_2{}, _1{})));
    auto v = make_tensor(v_data + 0, make_layout(make_shape(_3{}, _2{}), make_stride(_2{}, _1{})));
    auto s = make_tensor<double>(make_shape(_1{}, _3{}));
    clear(s);
    gemm(q, k, s);

    auto reference = [&](double* output) {
        double sum = 0.0;
        output[0] = output[1] = 0.0;
        for (int i = 0; i < 3; ++i) {
            double logit = scale * (q_data[0] * k_data[2*i] + q_data[1] * k_data[2*i+1]);
            double weight = std::exp(logit);
            sum += weight;
            for (int j = 0; j < 2; ++j) output[j] += weight * v_data[2*i+j];
        }
        for (int j = 0; j < 2; ++j) output[j] /= sum;
        return std::log(sum);
    };
    double out[2];
    double lse = reference(out);
    double correction = dout[0] * out[0] + dout[1] * out[1];

    auto dy = make_tensor(dout + 0, make_shape(_1{}, _2{}));
    auto dp = make_tensor<double>(make_shape(_1{}, _3{}));
    auto ds = make_tensor<double>(make_shape(_1{}, _3{}));
    auto prob = make_tensor<double>(make_shape(_1{}, _3{}));
    clear(dp);
    gemm(dy, v, dp);
    for (int i = 0; i < 3; ++i) {
        prob(0, i) = std::exp(scale * s(0, i) - lse);
        ds(0, i) = scale * prob(0, i) * (dp(0, i) - correction);
    }

    auto kt = make_tensor(k.data(), make_layout(make_shape(_2{}, _3{}), make_stride(_1{}, _2{})));
    auto qt = make_tensor(q.data(), make_shape(_2{}, _1{}));
    auto dst = make_tensor(ds.data(), make_shape(_3{}, _1{}));
    auto pt = make_tensor(prob.data(), make_shape(_3{}, _1{}));
    auto dyt = make_tensor(dy.data(), make_shape(_2{}, _1{}));
    auto dq = make_tensor<double>(make_shape(_1{}, _2{}));
    auto dk = make_tensor<double>(make_shape(_3{}, _2{}));
    auto dv = make_tensor<double>(make_shape(_3{}, _2{}));
    clear(dq);
    clear(dk);
    clear(dv);
    gemm(ds, kt, dq);
    gemm(dst, qt, dk);
    gemm(pt, dyt, dv);

    auto loss = [&] {
        double output[2];
        reference(output);
        return dout[0] * output[0] + dout[1] * output[1];
    };
    auto finite_difference = [&](double& x) {
        constexpr double step = 1e-5;
        double saved = x;
        x = saved + step;
        double high = loss();
        x = saved - step;
        double low = loss();
        x = saved;
        return (high - low) / (2 * step);
    };
    for (int j = 0; j < 2; ++j) assert(std::abs(dq(0,j) - finite_difference(q_data[j])) < 1e-8);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 2; ++j) {
            assert(std::abs(dk(i,j) - finite_difference(k_data[2*i+j])) < 1e-8);
            assert(std::abs(dv(i,j) - finite_difference(v_data[2*i+j])) < 1e-8);
        }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
