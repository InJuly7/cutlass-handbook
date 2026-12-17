# 主机张量参考工具

通过小矩阵验证填值与结果比较.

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
