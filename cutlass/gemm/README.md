# 设备接口参数

把库提供的设备算子当成黑盒. 重点观察调用方传入的形状、指针、跨度和工作区.

- [ ] [Gemm::Arguments · 绑定指针与主维步长](gemm_arguments.cu)
  - `Gemm::Arguments` 将问题形状、矩阵引用和缩放因子打包为一次调用的参数
  - Gemm::Arguments 中 TensorRef 的 leading dimension 以元素计, 列主序 A 取 M, B 取 K
  - C 与 D 复用存储, 非零 beta 保留旧值贡献
  - 先修 [packed.cpp](../layout/packed.cpp), [gemm.cpp](../../cute/algorithm/gemm.cpp)

- [ ] [GemmUniversal / can_implement / get_workspace_size / initialize / run · 检查参数和工作区](gemm_universal.cu)
  - `GemmUniversal` 通过模式参数选择设备端矩阵乘调用方式
  - `can_implement` 检查当前配置能否处理给定参数
  - `get_workspace_size` 查询额外存储字节数
  - `initialize` 绑定本次参数和工作区
  - `run` 启动已初始化的操作
  - kGemm 的第三个参数设为 1, 表示不拆 K. batch_stride 跨矩阵, leading dimension 跨行
  - can_implement 后查询工作区, initialize 再运行. C 和 D 分开存放, 检查 C 保持不变
  - 先修 [gemm_arguments.cu](gemm_arguments.cu)

- [ ] [CollectiveBuilder / StageCountAutoCarveout / GemmUniversalAdapter · 从配置得到可调用类型](collective_builder.cu)
  - `CollectiveBuilder` 根据类型、架构和分块配置选择主循环或尾处理类型
  - `StageCountAutoCarveout` 为其他共享存储预留容量后推导级数
  - `GemmUniversalAdapter` 将内核类型包装为设备调用接口
  - CollectiveBuilder 先选 epilogue, StageCountAutoCarveout 扣除尾处理共享内存
  - GemmUniversalAdapter 连接参数检查、工作区、初始化和 run
  - make_cute_packed_stride 按 M-K-L、N-K-L 和 M-N-L 分别构建步长
  - 先修 [gemm_universal.cu](gemm_universal.cu), [make_cute_packed_stride.cpp](../layout/make_cute_packed_stride.cpp), [sm90_evt.cu](../epilogue/sm90_evt.cu)

- [ ] [DefaultGemmGrouped / sufficient · 按组传入形状和指针](gemm_grouped.cu)
  - `DefaultGemmGrouped` 从模板配置得到分组计算的内核类型
  - `sufficient` 根据问题集合估计所需线程块数
  - DefaultGemmGrouped 指定 SM80 TensorOp 和设备端调度
  - sufficient 按组估算 CTA 数量, Arguments 绑定每组的设备指针和步长数组
  - initialize 后调用 run, 分组检查结果
  - 先修 [gemm_universal.cu](gemm_universal.cu)
