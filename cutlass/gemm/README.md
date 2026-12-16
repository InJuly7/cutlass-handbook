# 从设备算子到 CollectiveBuilder

对照官方例 00 和 49. 前者用指针和主维步长描述矩阵, 后者把主循环和尾处理组合成共享一个参数入口的算子.

- [ ] [用 Gemm::Arguments 发起列主序 SGEMM](basic.cu)
  - TensorRef 的 leading dimension 以元素计, 列主序 A 取 M, B 取 K
  - C 与 D 复用存储, 非零 beta 保留旧值贡献
  - 先修 [sgemm.cpp](../../cute/algorithm/sgemm.cpp) · [源码 1](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/00_basic_gemm/basic_gemm.cu#L99-L137)

- [ ] [组装并执行 SM90 半精度 GEMM](builder.cu)
  - CollectiveBuilder 先选 epilogue, StageCountAutoCarveout 扣除尾处理共享内存
  - GemmUniversalAdapter 连接参数检查、工作区、初始化和 run
  - make_cute_packed_stride 按 M-K-L、N-K-L 和 M-N-L 分别构建步长
  - 先修 [basic.cu](basic.cu), [evt.cu](../pipeline/evt.cu) · [源码 1](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/49_hopper_gemm_with_collective_builder/49_collective_builder.cu#L307-L338) [源码 2](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/49_hopper_gemm_with_collective_builder/49_collective_builder.cu#L412-L420) [源码 3](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/49_hopper_gemm_with_collective_builder/49_collective_builder.cu#L437-L495)
