# CUTLASS 2.x GEMM 与融合尾处理

学习 CUTLASS 2.x 的 GEMM 内核、特化算子和 epilogue visitor。

- [ ] [DefaultGemmConfiguration · 读取架构和类型对应的默认分块](default_gemm_configuration.cu)
  - `DefaultGemmConfiguration` 读取架构和类型对应的默认分块
  - SM80 的 FP16 tensor-op GEMM 选择向量对齐和线程块形状。检查对齐能容纳半精度向量，且 K tile 能整除指令的 K。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tensor_op.cu](../tensor_op.cu), [sm80.cpp](../sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [DefaultGemm · 从经典 GEMM 选择 Mma、epilogue 与 swizzle](default_gemm_kernel.cu)
  - `DefaultGemm` 从经典 GEMM 选择 Mma、epilogue 与 swizzle
  - 构造 FP16 输入、FP32 累加的 SM80 GEMM 内核，核对 Mma 的 M/N/K 分块与配置一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [shape.cpp](../../../cute/layout/shape.cpp), [sm80.cpp](../sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [DefaultGemmUniversal · 选择经典通用 GEMM 的内部 kernel](default_gemm_universal_kernel.cu)
  - `DefaultGemmUniversal` 选择经典通用 GEMM 的内部 kernel
  - 以不做共轭的 A、B 配置构造通用内核。核对主循环 K 分块和可实例化的公开 Arguments。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [shape.cpp](../../../cute/layout/shape.cpp), [sm80.cpp](../sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [GemmUniversalBase · 为经典 GEMM 内核建立设备封装](gemm_universal_base.cu)
  - `GemmUniversalBase` 为经典 GEMM 内核建立设备封装
  - 将 DefaultGemmUniversal 生成的内核传给设备层 Base，检查公开内核和参数与原始内核一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [default_gemm_universal_kernel.cu](default_gemm_universal_kernel.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [BaseGrouped · 用 BaseGrouped 包装有分组调度的 GEMM](base_grouped_gemm.cu)
  - `BaseGrouped` 用 BaseGrouped 包装有分组调度的 GEMM
  - 按公开 kernel 类型构造设备封装，核对 BaseGrouped 保留底层的 Arguments 类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [default_gemm_grouped.cu](../default_gemm_grouped.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [group_schedule.cu](../group_schedule.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [RankK · 构造只更新一侧三角区的 SYRK](rank_k.cu)
  - `RankK` 构造只更新一侧三角区的 SYRK
  - 以列主序和 FP64 构造对称秩 K 更新，检查输出配置为下三角，并验证参数类型存在。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [blas_mode.cpp](../../layout/blas_mode.cpp), [fill_mode.cpp](../../layout/fill_mode.cpp)

- [ ] [Rank2K · 构造同时读取 A 和 B 的对称秩 2K 更新](rank_2k.cu)
  - `Rank2K` 构造同时读取 A 和 B 的对称秩 2K 更新
  - 构造 FP64 的 Rank2K 设备接口，检查三角区配置及双输入参数类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [blas_mode.cpp](../../layout/blas_mode.cpp), [fill_mode.cpp](../../layout/fill_mode.cpp)

- [ ] [Trmm · 构造左侧非单位下三角矩阵乘法](trmm_device.cu)
  - `Trmm` 构造左侧非单位下三角矩阵乘法
  - 核对设备接口读取左操作数的下三角。尾处理仅使用 alpha 缩放乘积。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [scale_type.cu](../scale_type.cu), [sm80.cpp](../sm80.cpp), [diag_type.cpp](../../layout/diag_type.cpp), [fill_mode.cpp](../../layout/fill_mode.cpp), [side_mode.cpp](../../layout/side_mode.cpp)

- [ ] [Symm · 构造从一侧三角区重建对称输入的运算](symm_device.cu)
  - `Symm` 构造从一侧三角区重建对称输入的运算
  - 读取左操作数的下三角，并用对称性解释上半部分。验证模板选出的边与填充模式。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [fill_mode.cpp](../../layout/fill_mode.cpp), [side_mode.cpp](../../layout/side_mode.cpp)

- [ ] [DefaultRank2KGrouped · 为分组秩 2K 更新选择调度策略](default_rank_2k_grouped.cu)
  - `DefaultRank2KGrouped` 为分组秩 2K 更新选择调度策略
  - 使用 FP64 下三角配置，指定由设备决定分组调度并验证生成的 kernel 参数可实例化。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [group_schedule.cu](../group_schedule.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [blas_mode.cpp](../../layout/blas_mode.cpp), [fill_mode.cpp](../../layout/fill_mode.cpp)

- [ ] [Rank2KGrouped · 将 Rank2K 分组内核接到设备入口](rank_2k_grouped_device.cu)
  - `Rank2KGrouped` 将 Rank2K 分组内核接到设备入口
  - 将由设备计算分组任务的内核包装为设备接口，并核对参数类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [default_rank_2k_grouped.cu](default_rank_2k_grouped.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [group_schedule.cu](../group_schedule.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [blas_mode.cpp](../../layout/blas_mode.cpp), [fill_mode.cpp](../../layout/fill_mode.cpp)

- [ ] [GemmSparseUniversal · 构造接收稀疏元数据的旧版通用 GEMM](gemm_sparse_universal.cu)
  - `GemmSparseUniversal` 构造接收稀疏元数据的旧版通用 GEMM
  - 用 SM80 INT4 输入构造 2:4 结构化稀疏内核，并核对公开稀疏压缩比例常量。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [sm80.cpp](../sm80.cpp), [int4.cpp](../../numeric/int4.cpp)

- [ ] [GemmWithKReduction · 在 GEMM 中选择 A 或 B 的 K 轴归约](gemm_with_k_reduction.cu)
  - `GemmWithKReduction` 在 GEMM 中选择 A 或 B 的 K 轴归约
  - 使用相同的矩阵形状实例化两个版本，验证只切换归约轴的操作数就会生成不同的内核类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [LinearCombinationResidualBlock · 在尾处理中合并 bias 与两路残差](linear_combination_residual_block.cu)
  - `LinearCombinationResidualBlock` 在尾处理中合并 bias 与两路残差
  - 不引入非线性激活，用不同的 alpha 和 beta 核对累加器、bias 和两路残差的贡献。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_activation.cu](../../numeric/identity_activation.cu), [plus.cpp](../../epilogue/plus.cpp)

- [ ] [GemmUniversalWithBroadcast · 构造支持广播和残差尾处理的通用 GEMM](gemm_universal_broadcast.cu)
  - `GemmUniversalWithBroadcast` 构造支持广播和残差尾处理的通用 GEMM
  - 将两路残差运算作为尾处理传入经典 GEMM 的设备适配器。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [linear_combination_residual_block.cu](linear_combination_residual_block.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [identity_activation.cu](../../numeric/identity_activation.cu), [half_t.cpp](../../numeric/half_t.cpp), [plus.cpp](../../epilogue/plus.cpp)

- [ ] [LinearCombinationGenericWithScalingAndAbsMax · 配置带缩放和绝对最大值的 FP8 尾处理](linear_scaling_absmax.cu)
  - `LinearCombinationGenericWithScalingAndAbsMax` 配置带缩放和绝对最大值的 FP8 尾处理
  - 生成每次处理 8 个 FP8 输出元素的缩放尾处理，确认绝对最大值统计使用 FP32。
  - CUDA 目标架构 `sm_90a`
  - 先修 [relu.cu](../../epilogue/relu.cu), [float_e4m3.cpp](../../../cute/arch/float_e4m3.cpp)

- [ ] [DefaultGemmWithAbsMax · 从 FP8 GEMM 生成带 amax 的内核](default_gemm_absmax.cu)
  - `DefaultGemmWithAbsMax` 从 FP8 GEMM 生成带 amax 的内核
  - 为 Ada FP8 GEMM 实例化缩放和绝对最大值尾处理，验证内部 Arguments 类型可用。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_scaling_absmax.cu](linear_scaling_absmax.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [relu.cu](../../epilogue/relu.cu), [sm89_arch_tag.cpp](../../arch/sm89_arch_tag.cpp), [float_e4m3.cpp](../../../cute/arch/float_e4m3.cpp)

- [ ] [GemmUniversalWithAbsMax · 暴露带 FP8 缩放与 amax 参数的设备接口](gemm_universal_absmax.cu)
  - `GemmUniversalWithAbsMax` 暴露带 FP8 缩放与 amax 参数的设备接口
  - 构造 Ada FP8 通用 GEMM，检查设备层保留与内部 kernel 相同的参数类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_scaling_absmax.cu](linear_scaling_absmax.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [relu.cu](../../epilogue/relu.cu), [sm89_arch_tag.cpp](../../arch/sm89_arch_tag.cpp), [float_e4m3.cpp](../../../cute/arch/float_e4m3.cpp)

- [ ] [OutputTileThreadLayout · 从 CTA tile 生成尾处理线程图](output_tile_thread_layout.cu)
  - `OutputTileThreadLayout` 从 CTA tile 生成尾处理线程图
  - 使用 128×128 的块和 64×64 的 warp。检查每条向量访问含四个 FP32 元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [VisitorAccFetch · 将累加器片段作为尾处理树的输入](sm80_visitor_acc_fetch.cu)
  - `VisitorAccFetch` 将累加器片段作为尾处理树的输入
  - 一个 warp 逐线程构造累加值，用 VisitorAccFetch 的访问回调验证片段原样返回。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../../numeric/array.cpp), [ev_visit.cu](../../epilogue/ev_visit.cu)

- [ ] [VisitorAuxStore · 给旧版尾处理树指定外部输出和步长](sm80_visitor_aux_store.cu)
  - `VisitorAuxStore` 给旧版尾处理树指定外部输出和步长
  - 配置 FP32 辅助输出与三轴步长，验证默认指针为空以及每向量四个元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [round_style.cu](../../epilogue/round_style.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [output_tile_thread_layout.cu](output_tile_thread_layout.cu), [sm80.cpp](../sm80.cpp), [stride_type.cpp](../../../cute/layout/stride_type.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [Sm80EVT · 将累加器读取接到辅助输出节点](sm80_evt_tree.cu)
  - `Sm80EVT` 将累加器读取接到辅助输出节点
  - 用一个叶节点和一个根节点构成 SM80 尾处理树，实例化用于设备参数封送的 Arguments。
  - CUDA 目标架构 `sm_90a`
  - 先修 [round_style.cu](../../epilogue/round_style.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [output_tile_thread_layout.cu](output_tile_thread_layout.cu), [sm80.cpp](../sm80.cpp), [stride_type.cpp](../../../cute/layout/stride_type.cpp), [sm80_visitor_acc_fetch.cu](sm80_visitor_acc_fetch.cu), [sm80_visitor_aux_store.cu](sm80_visitor_aux_store.cu), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [DefaultGemmWithVisitor · 为旧版通用 GEMM 选择 visitor 尾处理](default_gemm_with_visitor.cu)
  - `DefaultGemmWithVisitor` 为旧版通用 GEMM 选择 visitor 尾处理
  - 将读取累加器并写入辅助输出的尾处理树传给 SM80 GEMM，验证所得主循环和参数类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [round_style.cu](../../epilogue/round_style.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [output_tile_thread_layout.cu](output_tile_thread_layout.cu), [shape.cpp](../../../cute/layout/shape.cpp), [sm80.cpp](../sm80.cpp), [sm80_evt_tree.cu](sm80_evt_tree.cu), [stride_type.cpp](../../../cute/layout/stride_type.cpp), [sm80_visitor_acc_fetch.cu](sm80_visitor_acc_fetch.cu), [sm80_visitor_aux_store.cu](sm80_visitor_aux_store.cu), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [GemmWithEpilogueVisitor · 将主循环、visitor 尾处理和调度接成内核](gemm_with_epilogue_visitor.cu)
  - `GemmWithEpilogueVisitor` 将主循环、visitor 尾处理和调度接成内核
  - 分别传入主循环、尾处理树所在的 epilogue 和网格调度，验证生成类型与构建器默认选择的内核基类一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_gemm_with_visitor.cu](default_gemm_with_visitor.cu)

- [ ] [SparseGemmWithVisitor · 在结构化稀疏 GEMM 后连接 visitor](sparse_gemm_with_visitor.cu)
  - `SparseGemmWithVisitor` 在结构化稀疏 GEMM 后连接 visitor
  - 实例化 SM80 INT4 稀疏 GEMM，输出节点接受 INT32 累加器。核对保留下来的稀疏比例。
  - CUDA 目标架构 `sm_90a`
  - 先修 [round_style.cu](../../epilogue/round_style.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [tensor_op.cu](../tensor_op.cu), [op_saturate.cu](../op_saturate.cu), [output_tile_thread_layout.cu](output_tile_thread_layout.cu), [sm80.cpp](../sm80.cpp), [sm80_evt_tree.cu](sm80_evt_tree.cu), [stride_type.cpp](../../../cute/layout/stride_type.cpp), [sm80_visitor_acc_fetch.cu](sm80_visitor_acc_fetch.cu), [sm80_visitor_aux_store.cu](sm80_visitor_aux_store.cu), [int4.cpp](../../numeric/int4.cpp)

- [ ] [GemmComplex · 用复数 GEMM 参考实现校验实部和虚部](reference_gemm_complex.cu)
  - `GemmComplex` 用复数 GEMM 参考实现校验实部和虚部
  - 用 1×1 矩阵验证共轭乘法，确认 (1−2i)(3+i) 的实部为 5，虚部为 −5。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [tensor_ref.cpp](../../layout/tensor_ref.cpp), [complex_number.cpp](../../numeric/complex_number.cpp)

- [ ] [GemmPlanarComplex · 执行实部和虚部分开存放的复数 GEMM](reference_gemm_planar_complex.cu)
  - `GemmPlanarComplex` 执行实部和虚部分开存放的复数 GEMM
  - 用 CUTLASS 设备参考实现计算 1×1 复数乘法，并在主机逐个核对两个输出平面。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [complex_number.cpp](../../numeric/complex_number.cpp)
