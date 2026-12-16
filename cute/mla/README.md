# FlashInfer 的 MLA 解码

SM80 解码路径把 Q 和压缩 KV 按向量搬运. 算完注意力分数后, 同一块 KV 存储要换方向参与输出乘法.

- [ ] [按 128 位重新划分 FP16 行](vector.cpp)
  - recast 沿连续轴把 8 个 half 合成一个访问单位
  - local_partition 在新单位上分工, 不能继续用原元素数作边界
  - 先修 [tail.cpp](../copy/tail.cpp) · [源码 1](https://github.com/flashinfer-ai/flashinfer/blob/c574dfdbb4f9213d1b30de3898ef83f0c07651ca/include/flashinfer/attention/decode_mla_cute_sm80.cuh#L213-L234)

- [ ] [转置 KV 并保留流水线槽位](stages.cpp)
  - composition 把 (通道,token,stage) 坐标映射回原存储
  - 比较两个 stage 的全部偏移, 检查跨槽别名
  - 先修 [transpose.cpp](../layout/transpose.cpp), [bytes.cpp](../../cutlass/pipeline/bytes.cpp) · [源码 1](https://github.com/flashinfer-ai/flashinfer/blob/c574dfdbb4f9213d1b30de3898ef83f0c07651ca/include/flashinfer/attention/decode_mla_cute_sm80.cuh#L286-L300)

- [ ] [同一解码过程切换两种 MMA](phases.cpp)
  - 分数阶段用 K=16 的原子, 输出阶段改用 K=8
  - 改变 warp 网格会改变覆盖的 M,N 范围及线程数
  - 先修 [mma.cpp](../atom/mma.cpp) · [源码 1](https://github.com/flashinfer-ai/flashinfer/blob/c574dfdbb4f9213d1b30de3898ef83f0c07651ca/include/flashinfer/attention/decode_mla_cute_sm80.cuh#L236-L250) [源码 2](https://github.com/flashinfer-ai/flashinfer/blob/c574dfdbb4f9213d1b30de3898ef83f0c07651ca/include/flashinfer/attention/decode_mla_cute_sm80.cuh#L280-L294)
