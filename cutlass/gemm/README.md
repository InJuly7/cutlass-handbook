# 从设备算子到 CollectiveBuilder

从指针和主维步长开始. Lei Mao 的 backup/gemm_api_v3 使用 device::GemmUniversal. 最后一例再看 NVIDIA 官方例 49 的 CollectiveBuilder 和 GemmUniversalAdapter.

- [ ] [用 Gemm::Arguments 发起列主序 SGEMM](basic.cu)
  - Gemm::Arguments 中 TensorRef 的 leading dimension 以元素计, 列主序 A 取 M, B 取 K
  - C 与 D 复用存储, 非零 beta 保留旧值贡献
  - 先修 [sgemm.cpp](../../cute/algorithm/sgemm.cpp) · [源码 1](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/00_basic_gemm/basic_gemm.cu#L99-L137) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/gemm_api_v2/main.cu#L59-L66)

- [ ] [GemmUniversal 分开指定矩阵跨度与行步长](universal.cu)
  - kGemm 的第三个参数设为 1, 表示不拆 K. batch_stride 跨矩阵, leading dimension 跨行
  - can_implement 后查询工作区, initialize 再运行. C 和 D 分开存放, 检查 C 保持不变
  - 先修 [basic.cu](basic.cu) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/gemm_api_v3/main.cu#L176-L180) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/gemm_api_v3/main.cu#L307-L316) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/gemm_api_v3/main.cu#L317-L324) [源码 4](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/gemm_api_v3/main.cu#L379-L388)

- [ ] [组装并执行 SM90 半精度 GEMM](builder.cu)
  - CollectiveBuilder 先选 epilogue, StageCountAutoCarveout 扣除尾处理共享内存
  - GemmUniversalAdapter 连接参数检查、工作区、初始化和 run
  - make_cute_packed_stride 按 M-K-L、N-K-L 和 M-N-L 分别构建步长
  - 先修 [basic.cu](basic.cu), [evt.cu](../pipeline/evt.cu) · [源码 1](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/49_hopper_gemm_with_collective_builder/49_collective_builder.cu#L307-L338) [源码 2](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/49_hopper_gemm_with_collective_builder/49_collective_builder.cu#L412-L420) [源码 3](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/49_hopper_gemm_with_collective_builder/49_collective_builder.cu#L437-L495)
