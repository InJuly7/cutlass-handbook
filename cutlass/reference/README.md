# 张量参考工具

通过小张量核对主机端误差指标和设备端参考操作.

- [ ] [TensorFill · 填充指定常量](tensor_fill.cu)
  - `TensorFill` 按 TensorView 的逻辑范围访问元素.
  - 对有行间空位的视图填值. 只写逻辑坐标, 偏移 3 保持 0.
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp)

- [ ] [TensorFillIdentity · 写入单位矩阵](tensor_fill_identity.cu)
  - `TensorFillIdentity` 按 TensorView 的逻辑范围访问元素.
  - 对角位置写 1, 其余逻辑位置写 0.
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp)

- [ ] [TensorEquals · 逐坐标核对结果](tensor_equals.cpp)
  - `TensorEquals` 按 TensorView 的逻辑范围访问元素.
  - 行距分别为 5 和 3 的视图按逻辑坐标比较. 改一项后不再相等.
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp)

- [ ] [TensorCopy · 在两种内存布局间按坐标复制](tensor_copy.cpp)
  - `TensorCopy` 遍历逻辑坐标, 通过各自的布局读写元素.
  - 源按行连续, 目标按列连续. 保持每个坐标的值, 目标内存顺序随布局改变.
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp), [column_major.cpp](../layout/column_major.cpp)

- [ ] [BlockFillSequential · 在设备缓冲区生成等差数列](block_fill_sequential.cu)
  - `BlockFillSequential` 参数按增量、初值的顺序给出. 生成连续区间中的元素.
  - 从 7 开始每项加 3, 得到 7,10,13,16.
  - 先修 [device_allocation.cu](../runtime/device_allocation.cu)

- [ ] [relatively_equal · 比较数值时同时考虑尺度和近零区间](relatively_equal.cpp)
  - `relatively_equal` 浮点输入按绝对值之和计算相对容差. 近零区间使用给定的误差尺度下限.
  - 检查常规尺度能容忍小偏差, 近零时阈值受下限控制.
  - 先修 无

- [ ] [GettMainloopParams · 装配主机参考 GEMM 的输入视图](gett_mainloop_params.cu)
  - `GettMainloopParams` 持有 A 和 B 的 CuTe 张量视图及累加类型.
  - A 的形状是 M×K, B 的形状是 N×K. 核对两个视图的索引.
  - 先修 [make_tensor.cpp](../../cute/tensor/make_tensor.cpp), [shape_of.cpp](../../cute/layout/shape_of.cpp)

- [ ] [GettEpilogueParams · 装配参考 Gemm3x 的尾处理参数](gett_epilogue_params.cu)
  - `GettEpilogueParams` 按 TensorC 和 TensorD 持有源、目标张量, 并保存 alpha、beta 两个权重.
  - 构造非零 alpha 和 beta, 核对参数视图引用各自的内存.
  - 先修 [make_tensor.cpp](../../cute/tensor/make_tensor.cpp)

- [ ] [Gemm3x · 在主机生成 CUTLASS 3.x 的 GEMM 参考值](gemm3x.cu)
  - `Gemm3x` 用 CuTe 布局执行主循环与尾处理. B 按 N×K 读取, 末轴显式传入一个批次, 输出为 M×N×1.
  - 独立以标量循环核对每个结果, 包含非零 beta.
  - 先修 [gett_mainloop_params.cu](gett_mainloop_params.cu), [gett_epilogue_params.cu](gett_epilogue_params.cu)

- [ ] [TensorNorm · 求逻辑张量的二范数](tensor_norm.cu)
  - `TensorNorm` 在主机端累加视图中元素的模平方并开方. 布局决定哪些存储位置被纳入计算.
  - 两行两列的视图只包含 3、4、0、-12, 跳过行尾填充后范数为 13.
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp)

- [ ] [TensorRelativeErrorMetric · 按参考张量范数归一化误差](tensor_relative_error_metric.cu)
  - `TensorRelativeErrorMetric` 计算差值的二范数与参考张量二范数之比.
  - 在参考范数非零时核对 1/5 的误差. 交换实参后分母改变, 验证参考张量的位置.
  - 先修 [tensor_norm.cu](tensor_norm.cu)

- [ ] [TensorReLu · 对设备张量原地应用阈值](tensor_relu.cu)
  - `TensorReLu` 通过 TensorView 的逻辑坐标原地把低于阈值的元素提升到阈值.
  - 分别使用默认阈值 0 和显式阈值 2. 核对未包含在视图范围的行尾元素不参与操作.
  - CUDA 目标架构 `sm_90a`
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp), [device_allocation.cu](../runtime/device_allocation.cu)

- [ ] [BlockFillRandomGaussian · 用固定种子填充设备缓冲区](block_fill_random_gaussian.cu)
  - `BlockFillRandomGaussian` 向连续设备元素写入由指定种子、均值和标准差控制的高斯样本.
  - 重复使用相同种子得到相同序列. 标准差设为 0 时, 所有样本等于指定均值.
  - CUDA 目标架构 `sm_90a`
  - 先修 [block_fill_uniform.cu](../runtime/block_fill_uniform.cu)

- [ ] [cutlass::Distribution · 配置参考数据的分布](distribution.cpp)
  - `cutlass::Distribution` 用带标签的配置保存分布及量化设置. 切换标签后读取相应的参数.
  - 分别核对均匀分布的范围和高斯分布的均值、标准差.
  - 先修 无

- [ ] [BlockFillRandom · 按分布配置选择设备填充方式](block_fill_random.cu)
  - `BlockFillRandom` 通过 Distribution 的标签把同一缓冲区填充入口分发到不同的生成器.
  - 对同一缓冲区切换均匀分布和高斯分布. 用退化的分布核对两次写入的值.
  - CUDA 目标架构 `sm_90a`
  - 先修 [distribution.cpp](distribution.cpp), [block_fill_random_gaussian.cu](block_fill_random_gaussian.cu)

- [ ] [cutlass::dequantize · 按分组 scale 和零偏反量化](dequantize.cu)
  - `cutlass::dequantize` 沿 K 轴按组广播 scale 与零偏, 对每个元素计算量化值乘 scale 再加零偏.
  - 两个输入行各含两个 K 分组. 检查 INT4 值、跨列的组广播和每行不同的 scale 与零偏.
  - CUDA 目标架构 `sm_90a`
  - 先修 [int4.cpp](../numeric/int4.cpp), [array.cpp](../numeric/array.cpp), [make_layout.cpp](../../cute/layout/make_layout.cpp), [make_stride.cpp](../../cute/layout/make_stride.cpp), [data.cpp](../../cute/tensor/data.cpp), [device_allocation.cu](../runtime/device_allocation.cu)
