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

- [ ] [Gemm::kThreadCount · 读取经典 GEMM 的 CTA 启动线程数](kernel_gemm_thread_count.cu)
  - `Gemm::kThreadCount` 读取内核启动时每个 CTA 的线程数
  - 保持 warp tile 为 64×64。把 CTA tile 从 64×64 扩到 128×128，核对公开的启动线程数从 32 变为 128。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_gemm_kernel.cu](default_gemm_kernel.cu)

- [ ] [DefaultGemmUniversal · 选择经典通用 GEMM 的内部 kernel](default_gemm_universal_kernel.cu)
  - `DefaultGemmUniversal` 选择经典通用 GEMM 的内部 kernel
  - 以不做共轭的 A、B 配置构造通用内核。核对主循环 K 分块和可实例化的公开 Arguments。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [shape.cpp](../../../cute/layout/shape.cpp), [sm80.cpp](../sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [GemmUniversal::PermuteALayout · 查看输入 A 的置换类型](gemm_universal_permute_a_layout.cu)
  - `GemmUniversal::PermuteALayout` 经典设备层 GemmUniversal 通过别名公开输入 A 的地址置换类型。
  - 核对默认 NoPermute，再把输入 A 的模板参数改成四维行主序置换并核对别名。
  - 先修 [no_permute.cu](../../layout/no_permute.cu), [tensor_4d_permute_0213_row_major.cu](../../layout/tensor_4d_permute_0213_row_major.cu), [device_gemm_universal_kernel.cu](../device_gemm_universal_kernel.cu), [default_gemm_universal_kernel.cu](default_gemm_universal_kernel.cu)

- [ ] [GemmUniversal::PermuteBLayout · 查看输入 B 的置换类型](gemm_universal_permute_b_layout.cu)
  - `GemmUniversal::PermuteBLayout` 经典设备层 GemmUniversal 通过别名公开输入 B 的地址置换类型。
  - 核对默认 NoPermute，再把输入 B 的模板参数改成四维行主序置换并核对别名。
  - 先修 [no_permute.cu](../../layout/no_permute.cu), [tensor_4d_permute_0213_row_major.cu](../../layout/tensor_4d_permute_0213_row_major.cu), [device_gemm_universal_kernel.cu](../device_gemm_universal_kernel.cu), [default_gemm_universal_kernel.cu](default_gemm_universal_kernel.cu)

- [ ] [GemmUniversal::PermuteDLayout · 查看输出 D 的置换类型](gemm_universal_permute_d_layout.cu)
  - `GemmUniversal::PermuteDLayout` 经典设备层 GemmUniversal 通过别名公开输出 D 的地址置换类型。
  - 核对默认 NoPermute，再把输出 D 的模板参数改成四维行主序置换并核对别名。
  - 先修 [no_permute.cu](../../layout/no_permute.cu), [tensor_4d_permute_0213_row_major.cu](../../layout/tensor_4d_permute_0213_row_major.cu), [device_gemm_universal_kernel.cu](../device_gemm_universal_kernel.cu), [default_gemm_universal_kernel.cu](default_gemm_universal_kernel.cu)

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

- [ ] [LinearCombinationGenericWithScalingAndAbsMax::ElementOutput · 取得尾处理主输出类型](linear_scaling_absmax_element_output.cu)
  - `LinearCombinationGenericWithScalingAndAbsMax::ElementOutput` 读取 D 矩阵的元素类型.
  - 用 FP8 主输出、FP16 辅助输出和 FP32 累加, 核对读取的是主输出类型.
  - CUDA 目标架构 `sm_89`
  - 先修 [linear_scaling_absmax.cu](linear_scaling_absmax.cu), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [LinearCombinationGenericWithScalingAndAbsMax::ElementCompute · 取得尾处理计算类型](linear_scaling_absmax_element_compute.cu)
  - `LinearCombinationGenericWithScalingAndAbsMax::ElementCompute` 读取缩放与激活的计算类型.
  - 用 FP8 输出、FP64 累加和 FP32 计算, 核对运算类型由计算参数决定.
  - CUDA 目标架构 `sm_89`
  - 先修 [linear_scaling_absmax.cu](linear_scaling_absmax.cu), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [LinearCombinationGenericWithScalingAndAbsMax::ElementScalingFactor · 取得尾处理缩放系数类型](linear_scaling_absmax_element_scaling_factor.cu)
  - `LinearCombinationGenericWithScalingAndAbsMax::ElementScalingFactor` 用累加器类型存储缩放系数.
  - 核对 FP32 累加实例的缩放系数为 float. 改用 double 累加并保留 float 计算, 核对缩放系数随累加类型改变.
  - CUDA 目标架构 `sm_89`
  - 先修 [linear_scaling_absmax.cu](linear_scaling_absmax.cu), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [LinearCombinationGenericWithScalingAndAbsMax::ElementAbsmax · 取得最大绝对值统计类型](linear_scaling_absmax_element_absmax.cu)
  - `LinearCombinationGenericWithScalingAndAbsMax::ElementAbsmax` 读取接收最大绝对值的类型.
  - 分别使用 FP32 和 FP64 累加, 核对两种配置都以 float 存储绝对最大值.
  - CUDA 目标架构 `sm_89`
  - 先修 [linear_scaling_absmax.cu](linear_scaling_absmax.cu), [half_t.cpp](../../numeric/half_t.cpp)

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

- [ ] [GemmUniversalWithAbsMax::GemmKernel · 读取设备包装器选定的内核](gemm_universal_absmax_kernel.cu)
  - `GemmUniversalWithAbsMax::GemmKernel` 公开设备包装器选择的内核类型.
  - 验证带缩放和 amax 的设备包装器与其底层内核公开相同的参数类型。
  - CUDA 目标架构 `sm_89`
  - 先修 [gemm_universal_absmax.cu](gemm_universal_absmax.cu)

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
  - 在编译期核对 Sm80EVT 与 TreeVisitor2x 指向同一模板。Flux 用后者的模板实参提取树节点。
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

- [ ] [SparseGemmWithVisitor::GemmKernel · 读取设备包装器选定的内核](sparse_gemm_with_visitor_kernel.cu)
  - `SparseGemmWithVisitor::GemmKernel` 公开设备包装器选择的内核类型.
  - 验证 INT4 稀疏内核保留设备包装器公开的 2:4 稀疏比例。
  - CUDA 目标架构 `sm_80`
  - 先修 [sparse_gemm_with_visitor.cu](sparse_gemm_with_visitor.cu)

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

- [ ] [GemmGroupedProblemSizeHelper · 把分组 GEMM 的问题坐标换算成 tile 数](grouped_problem_size_helper.cu)
  - `GemmGroupedProblemSizeHelper` 把分组 GEMM 的问题坐标换算成 tile 数
  - 用非方形 tile 验证向上取整。打开转置选项后交换 M、N，保留 K 并得到不同的 tile 数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_coord.cpp](../../layout/gemm_coord.cpp), [gemm_shape.cu](../gemm_shape.cu)

- [ ] [GemmGroupedProblemVisitor · 在设备端把全局 tile 序号映射到分组问题](grouped_problem_visitor.cu)
  - `GemmGroupedProblemVisitor` 在设备端把全局 tile 序号映射到分组问题
  - 一个 warp 遍历两个问题的三个 tile，逐个核对问题下标、问题内 tile 下标和遍历终止。
  - CUDA 目标架构 `sm_90a`
  - 先修 [grouped_problem_size_helper.cu](grouped_problem_size_helper.cu), [group_schedule.cu](../group_schedule.cu)

- [ ] [DefaultMmaTensorOp · 从指令 tile 选择整 warp 的 MMA 类型](default_mma_tensor_op.cu)
  - `DefaultMmaTensorOp` 从指令 tile 选择整 warp 的 MMA 类型
  - 把 FP16 的 16×8×16 指令映射到 32×32×16 的 warp tile，核对 C 累加片段元素数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../gemm_shape.cu), [shape.cpp](../../../cute/layout/shape.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [DefaultMmaCore · 由分块和操作数布局生成共享迭代器与 warp 策略](default_mma_core.cu)
  - `DefaultMmaCore` 由分块和操作数布局生成共享迭代器与 warp 策略
  - 同一个 128×128×32 CTA tile 由四个 64×64×32 warp tile 组成，核对线程数和计算策略的 warp tile。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_tensor_op.cu](default_mma_tensor_op.cu), [tensor_op.cu](../tensor_op.cu)

- [ ] [DefaultMmaCore::kThreads · 读取经典 GEMM 主循环的线程数](default_mma_core_threads.cu)
  - `DefaultMmaCore::kThreads` 读取经典 GEMM 主循环的线程数
  - 将线程块 tile 分为 2×2×2 个 warp tile，核对 SM75 的双缓冲和 SM80 的多级流水线均有 256 个参与线程。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_core.cu](default_mma_core.cu)

- [ ] [DefaultMmaCore::WarpCount · 读取经典 GEMM 配置的 MNK warp 数](default_mma_core_warp_count.cu)
  - `DefaultMmaCore::WarpCount` 读取经典 GEMM 配置的 MNK warp 数
  - 用 128×64×64 CTA tile 和 32×64×32 warp tile 核对 (4,1,2) 及总线程数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_core.cu](default_mma_core.cu), [default_mma_core_threads.cu](default_mma_core_threads.cu)

- [ ] [DefaultMmaCore::MmaPolicy · 取出经典主循环的 warp 策略](default_mma_core_mma_policy.cu)
  - `DefaultMmaCore::MmaPolicy` 取得配置选定的 warp 级乘加算子及其 K 轴分区策略。
  - 同一个 CTA 的 K tile 是 64，每个 warp 的 K tile 是 32。SM75 两级与 SM80 三级配置均保留 2 个 K 分区及同一 warp tile 形状。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_core.cu](default_mma_core.cu)

- [ ] [DefaultMmaCore::SmemIteratorB · 取出写入共享内存的 B 迭代器](default_mma_core_smem_iterator_b.cu)
  - `DefaultMmaCore::SmemIteratorB` 取得经典 GEMM 配置选定的、用于把 B tile 写入共享内存的迭代器类型。
  - 两级和三级配置都保留 FP16 元素与各自的 B 共享内存布局，覆盖大小为 K×N 的 64×64 分块。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_core.cu](default_mma_core.cu)

- [ ] [DefaultMmaCore::SmemIteratorA · 取得共享内存写入的 A 迭代器](default_mma_core_smem_iterator_a.cu)
  - `DefaultMmaCore::SmemIteratorA` 取得共享内存写入的 A 迭代器
  - 核对两级和三级配置中 A 迭代器的元素类型、共享内存布局和 M×K 分块。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_core.cu](default_mma_core.cu)

- [ ] [DefaultMmaCore::IteratorThreadMapA · 读取 A 操作数的线程映射](default_mma_core_iterator_thread_map_a.cu)
  - `DefaultMmaCore::IteratorThreadMapA` 读取 A 操作数的线程映射
  - 两级和三级 FP16 配置的 A 分块在连续方向覆盖 K，在另一方向覆盖 M。检查每次访问的八个元素及 CTA 的向量总数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_core.cu](default_mma_core.cu), [default_mma_core_threads.cu](default_mma_core_threads.cu), [default_mma_core_smem_iterator_a.cu](default_mma_core_smem_iterator_a.cu)

- [ ] [DefaultMmaCore::IteratorThreadMapB · 读取 B 操作数的线程映射](default_mma_core_iterator_thread_map_b.cu)
  - `DefaultMmaCore::IteratorThreadMapB` 读取 B 操作数的线程映射
  - 两级和三级 FP16 配置的 B 分块在连续方向覆盖 K，在另一方向覆盖 N。检查每次访问的八个元素及 CTA 的向量总数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_core.cu](default_mma_core.cu), [default_mma_core_threads.cu](default_mma_core_threads.cu), [default_mma_core_smem_iterator_b.cu](default_mma_core_smem_iterator_b.cu)

- [ ] [DefaultMma · 从架构、元素和访问对齐配置生成主循环](default_mma.cu)
  - `DefaultMma` 从架构、元素和访问对齐配置生成主循环
  - 构造 SM80 的 FP16 双输入主循环，核对 A 的访问向量以及流水线级数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_core.cu](default_mma_core.cu), [predicated_tile_access_iterator.cu](../../transform/predicated_tile_access_iterator.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp)

- [ ] [DefaultMma::MmaCore · 取得设备流水线的经典 MMA 配置](default_mma_mma_core.cu)
  - `DefaultMma::MmaCore` 取得设备流水线的经典 MMA 配置
  - 对比 16 字节和 8 字节的 A 访问，核对公开的 DefaultMmaCore 分别使用 Global 和 Always 缓存策略。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma.cu](default_mma.cu), [cache_operation.cpp](../../../cute/arch/cache_operation.cpp)

- [ ] [MmaPipelined · 组装两级双缓冲的经典 CTA 主循环](mma_pipelined.cu)
  - `MmaPipelined` 组装两级双缓冲的经典 CTA 主循环
  - 用 SIMT 配置提供全局和共享迭代器，显式组装 MmaPipelined 并核对它与设备默认主循环类型一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma.cu](default_mma.cu), [gemm_shape.cu](../gemm_shape.cu), [op_class_simt.cu](../op_class_simt.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp)

- [ ] [MmaMultistage · 组装 SM80 的三级异步 CTA 主循环](mma_multistage.cu)
  - `MmaMultistage` 组装 SM80 的三级异步 CTA 主循环
  - 显式把全局和共享迭代器、缓存策略与调度级数接到主循环，核对三阶段配置等于构建器选出的类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma.cu](default_mma.cu), [gemm_shape.cu](../gemm_shape.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [MmaMultistage::SmemIteratorB · 读取三级主循环公开的 B 迭代器](mma_multistage_smem_iterator_b.cu)
  - `MmaMultistage::SmemIteratorB` 多级主循环把模板接收的 B 共享内存迭代器类型公开给上层内核。
  - 使用默认 SM80 FP16 配置实例化三级主循环，验证公开的迭代器类型与配置指定的类型相同。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_core_smem_iterator_b.cu](default_mma_core_smem_iterator_b.cu), [mma_multistage.cu](mma_multistage.cu)

- [ ] [MmaMultistage::SmemIteratorA · 取得多阶段流水线的共享 A 迭代器](mma_multistage_smem_iterator_a.cu)
  - `MmaMultistage::SmemIteratorA` 取得多阶段流水线的共享 A 迭代器
  - 验证三级主循环保留配置传入的共享 A 写入迭代器，且分块仍覆盖 M×K。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_mma_core.cu](default_mma_mma_core.cu), [default_mma_core_smem_iterator_a.cu](default_mma_core_smem_iterator_a.cu), [mma_multistage.cu](mma_multistage.cu)

- [ ] [MmaBase::WarpCount · 读取主循环继承的 warp 分块](mma_base_warp_count.cu)
  - `MmaBase::WarpCount` 读取主循环继承的 warp 分块
  - 从三级主循环的基类取出 WarpCount，核对 4 个 M 分片、1 个 N 分片和 2 个 K 分片。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_multistage.cu](mma_multistage.cu)

- [ ] [VisitorCompute · 用可配置的逐元素函数合并尾处理片段](sm80_visitor_compute.cu)
  - `VisitorCompute` 用可配置的逐元素函数合并尾处理片段
  - 将整数及半精度输入转换为 FP32，做加法后再转回 FP16，对一个 warp 的 128 个输出逐项核对。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../../numeric/array.cpp), [round_style.cu](../../epilogue/round_style.cu), [half_t.cpp](../../numeric/half_t.cpp), [make_shape.cpp](../../../cute/layout/make_shape.cpp), [plus.cpp](../../epilogue/plus.cpp), [ev_visit.cu](../../epilogue/ev_visit.cu)

- [ ] [VisitorScalarBroadcast · 向尾处理片段广播按批次选择的标量](sm80_visitor_scalar_broadcast.cu)
  - `VisitorScalarBroadcast` 向尾处理片段广播按批次选择的标量
  - 对同一个 warp 分别读取两个批次的标量，核对每 lane 的四个元素都使用该批次值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../../numeric/array.cpp), [stride_type.cpp](../../../cute/layout/stride_type.cpp), [make_shape.cpp](../../../cute/layout/make_shape.cpp), [ev_visit.cu](../../epilogue/ev_visit.cu)

- [ ] [VisitorRowBroadcast · 沿 M 轴广播一个随 N 变化的行向量](sm80_visitor_row_broadcast.cu)
  - `VisitorRowBroadcast` 沿 M 轴广播一个随 N 变化的行向量
  - 单 warp 对照各 lane 的列坐标，核对连续四个元素，并验证空指针时用默认值填满片段。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../../numeric/array.cpp), [gemm_shape.cu](../gemm_shape.cu), [output_tile_thread_layout.cu](output_tile_thread_layout.cu), [stride_type.cpp](../../../cute/layout/stride_type.cpp), [make_shape.cpp](../../../cute/layout/make_shape.cpp), [ev_visit.cu](../../epilogue/ev_visit.cu)

- [ ] [VisitorColBroadcast · 沿 N 轴广播一个随 M 变化的列向量](sm80_visitor_col_broadcast.cu)
  - `VisitorColBroadcast` 沿 N 轴广播一个随 M 变化的列向量
  - 单 warp 对照各 lane 的行坐标，核对同一行值广播到四个输出元素，并校验空指针默认值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../../numeric/array.cpp), [gemm_shape.cu](../gemm_shape.cu), [output_tile_thread_layout.cu](output_tile_thread_layout.cu), [make_shape.cpp](../../../cute/layout/make_shape.cpp), [ev_visit.cu](../../epilogue/ev_visit.cu)

- [ ] [VisitorAuxLoad · 由尾处理线程图按步载入辅助矩阵片段](sm80_visitor_aux_load.cu)
  - `VisitorAuxLoad` 由尾处理线程图按步载入辅助矩阵片段
  - 以 40 元素行跨距读一个 32×32 辅助矩阵，逐 lane 核对首个四元片段的行列坐标和值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../../numeric/array.cpp), [gemm_shape.cu](../gemm_shape.cu), [output_tile_thread_layout.cu](output_tile_thread_layout.cu), [stride_type.cpp](../../../cute/layout/stride_type.cpp), [make_shape.cpp](../../../cute/layout/make_shape.cpp), [ev_visit.cu](../../epilogue/ev_visit.cu)

- [ ] [ThreadblockSwizzleStreamK · 把一个输出 tile 的 K 迭代分给多个 CTA](threadblock_swizzle_stream_k.cu)
  - `ThreadblockSwizzleStreamK` 把一个输出 tile 的 K 迭代分给多个 CTA
  - 固定切分因子为 4，验证两个输出 tile 各分成四个工作区间，网格对齐到一个 16 SM 的波次，并对照单 SM 的数据并行分派。
  - CUDA 目标架构 `sm_90a`
  - 先修 [universal_mode.cpp](../universal_mode.cpp)

- [ ] [GemmUniversalStreamk · 为经典 GEMM 主循环接入 Stream-K 的分派和规约](gemm_universal_stream_k.cu)
  - `GemmUniversalStreamk` 为经典 GEMM 主循环接入 Stream-K 的分派和规约
  - 复用同一个 32×32 tile GEMM 的主循环与 epilogue，核对 Stream-K 内核的调度类型、warp 数和规约工作区容量。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_gemm_kernel.cu](default_gemm_kernel.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [threadblock_swizzle_stream_k.cu](threadblock_swizzle_stream_k.cu), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [TileWorkDesc · 判断一个 Stream-K CTA 是否负责 tile 在 K 轴上的首段或末段](stream_k_tile_work_desc.cu)
  - `TileWorkDesc` 判断一个 Stream-K CTA 是否负责 tile 在 K 轴上的首段或末段
  - 根据全局问题的 K 长度区分首段、中段和尾段，单 warp 核对两个标记的所有组合。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_gemm_kernel.cu](default_gemm_kernel.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [gemm_universal_stream_k.cu](gemm_universal_stream_k.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [threadblock_swizzle_stream_k.cu](threadblock_swizzle_stream_k.cu), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [BaseGroupedProblemVisitor · 保存分组问题和 CTA 的 tile 位置](base_grouped_problem_visitor.cu)
  - `BaseGroupedProblemVisitor` 保存分组问题和 CTA 的 tile 位置
  - 在一个 warp 上核对当前问题形状、初始 tile 序号以及按网格大小推进后的全局和组内序号。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_coord.cpp](../../layout/gemm_coord.cpp), [grouped_problem_size_helper.cu](grouped_problem_size_helper.cu), [gemm_shape.cu](../gemm_shape.cu)

- [ ] [ProblemInfo · 记录主机预计算的组编号和该组首个 tile](grouped_problem_info.cu)
  - `ProblemInfo` 记录主机预计算的组编号和该组首个 tile
  - 对照显式构造的问题信息和默认的空预取项，核对全局 tile 序号减去组起点得到组内编号。
  - CUDA 目标架构 `sm_90a`
  - 先修 [base_grouped_problem_visitor.cu](base_grouped_problem_visitor.cu), [grouped_problem_size_helper.cu](grouped_problem_size_helper.cu), [gemm_shape.cu](../gemm_shape.cu)

- [ ] [GroupedProblemVisitor · 主机预计算分组调度，设备按 CTA 预取 tile 序列](grouped_problem_visitor_host_precompute.cu)
  - `GroupedProblemVisitor` 主机预计算分组调度，设备按 CTA 预取 tile 序列
  - 用 2 个单 warp CTA 遍历 7 个 tile。预取深度为 2，核对交错分派、跨组切换、最后不完整的一批及提前停止。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_coord.cpp](../../layout/gemm_coord.cpp), [grouped_problem_size_helper.cu](grouped_problem_size_helper.cu), [gemm_shape.cu](../gemm_shape.cu), [group_schedule.cu](../group_schedule.cu), [grouped_problem_info.cu](grouped_problem_info.cu), [get_workspace_size.cu](../get_workspace_size.cu)

- [ ] [kernel::GemmGrouped · 把 GEMM 主循环、尾处理和问题访客组装成分组内核](kernel_gemm_grouped.cu)
  - `kernel::GemmGrouped` 把 GEMM 主循环、尾处理和问题访客组装成分组内核
  - 显式组装设备端调度的 GEMM kernel，核对默认构建器的类型和参数中的问题数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [default_gemm_grouped.cu](../default_gemm_grouped.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [group_schedule.cu](../group_schedule.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [sort_problems · 按 K 降序稳定重排分组尺寸和所有配套数组](sort_grouped_problems.cu)
  - `sort_problems` 按 K 降序稳定重排分组尺寸和所有配套数组
  - 四个问题中有两个相同 K。逐项核对稳定顺序、四个 leading dimension 和四个偏移数组。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [default_gemm_grouped.cu](../default_gemm_grouped.cu), [gemm_coord.cpp](../../layout/gemm_coord.cpp), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [group_schedule.cu](../group_schedule.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [device_grouped.cu](../device_grouped.cu), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [group_tile_count · 在主机镜像上计算整组 GEMM 的输出 tile 数](grouped_tile_count.cu)
  - `group_tile_count` 在主机镜像上计算整组 GEMM 的输出 tile 数
  - 核对非整除形状和 K 无关的 tile 数。缺少主机尺寸数组时返回 -1。
  - CUDA 目标架构 `sm_90a`
  - 先修 [complex_transform.cpp](../complex_transform.cpp), [default_gemm_grouped.cu](../default_gemm_grouped.cu), [gemm_coord.cpp](../../layout/gemm_coord.cpp), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../gemm_shape.cu), [group_schedule.cu](../group_schedule.cu), [linear_combination.cu](../linear_combination.cu), [tensor_op.cu](../tensor_op.cu), [op_multiply_add.cu](../op_multiply_add.cu), [sm80.cpp](../sm80.cpp), [device_grouped.cu](../device_grouped.cu), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [Rank2KGroupedProblemVisitorOffsetHelper · 把 SYR2K 的三角宏 tile 拆成两个实际列 tile](rank_2k_grouped_offset_helper.cu)
  - `Rank2KGroupedProblemVisitorOffsetHelper` 把 SYR2K 的三角宏 tile 拆成两个实际列 tile
  - 使用 64×32 的 CTA tile，验证每个宏 tile 在列方向对应两个 tile，行坐标保持不变。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../gemm_shape.cu)

- [ ] [Rank2KGroupedProblemSizeHelper · 统计含三角宏 tile 和补齐位置的工作量](rank_2k_grouped_size_helper.cu)
  - `Rank2KGroupedProblemSizeHelper` 统计含三角宏 tile 和补齐位置的工作量
  - 128×128 输出对应 2×4 tile 网格，分派 6 个三角实际 tile。132×132 输出对应 3×5 网格，补齐后分派 12 个位置。
  - CUDA 目标架构 `sm_90a`
  - 先修 [rank_2k_grouped_offset_helper.cu](rank_2k_grouped_offset_helper.cu)

- [ ] [Rank2KGroupedProblemVisitor · 为同一个 tile 序号分别计算上三角和下三角地址](rank_2k_grouped_problem_visitor.cu)
  - `Rank2KGroupedProblemVisitor` 为同一个 tile 序号分别计算上三角和下三角地址
  - 一个 warp 检查 64×32 tile 的非方形映射，核对两个 FillMode 的宏 tile 转置和实际列偏移。
  - CUDA 目标架构 `sm_90a`
  - 先修 [rank_2k_grouped_size_helper.cu](rank_2k_grouped_size_helper.cu), [grouped_problem_visitor_host_precompute.cu](grouped_problem_visitor_host_precompute.cu), [fill_mode.cpp](../../layout/fill_mode.cpp)

- [ ] [DefaultGemmConfiguration::EpilogueOutputOp · 读取架构的默认输出算子](default_gemm_configuration_output_op.cu)
  - `DefaultGemmConfiguration::EpilogueOutputOp` 读取架构的默认输出算子
  - SM80 FP16 TensorOp 且输出为 FP32 时，默认输出算子每次处理四个元素，使用 FP32 累加并计算缩放。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_gemm_configuration.cu](default_gemm_configuration.cu), [linear_combination.cu](../linear_combination.cu)

- [ ] [Rank2K::EpilogueOutputOp · 读取对称秩 2K 更新的输出算子](rank_2k_epilogue_output_op.cu)
  - `Rank2K::EpilogueOutputOp` 读取对称秩 2K 更新的输出算子
  - Rank2K 直接公开模板传入的 FP64 线性组合。用 Params 绑定 alpha 和 beta，并检查两者的值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [rank_2k.cu](rank_2k.cu), [linear_combination.cu](../linear_combination.cu)

- [ ] [Rank2KGrouped::EpilogueOutputOp · 读取对称秩 2K 更新的输出算子](rank_2k_grouped_epilogue_output_op.cu)
  - `Rank2KGrouped::EpilogueOutputOp` 读取对称秩 2K 更新的输出算子
  - Rank2KGrouped 经 BaseGrouped 转发内核的尾处理算子。核对它与配置中指定的 FP64 线性组合一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [rank_2k_grouped_device.cu](rank_2k_grouped_device.cu), [linear_combination.cu](../linear_combination.cu)

- [ ] [GemmHorizontalThreadblockSwizzle · 按 N 轴优先映射线程块](gemm_horizontal_threadblock_swizzle.cu)
  - `GemmHorizontalThreadblockSwizzle` 逻辑切分为 (M,N,K)，CUDA 网格将 N 映射到 x，M 映射到 y，K 切片映射到 z。
  - 对非方形矩阵和四个 K 分区核对网格形状，并用每块一个 warp 逐项校验设备端映射。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_coord.cpp](../../layout/gemm_coord.cpp)

- [ ] [GemmSplitKHorizontalThreadblockSwizzle · 按 N 轴优先映射线程块](gemm_splitk_horizontal_threadblock_swizzle.cu)
  - `GemmSplitKHorizontalThreadblockSwizzle` 逻辑切分为 (M,N,K)，CUDA 网格将 N 映射到 x，M 映射到 y，K 切片映射到 z。
  - 对非方形矩阵和四个 K 分区核对网格形状，并用每块一个 warp 逐项校验设备端映射。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_horizontal_threadblock_swizzle.cu](gemm_horizontal_threadblock_swizzle.cu), [gemm_coord.cpp](../../layout/gemm_coord.cpp)

- [ ] [BaseGrouped::ThreadblockShape · 读取分组设备包装器的 CTA 分块](base_grouped_threadblock_shape.cu)
  - `BaseGrouped::ThreadblockShape` 从底层 GEMM 主循环转发线程块的 M、N、K 形状。
  - 用 128×128×32 FP16 TensorOp 分块验证 BaseGrouped 与 GemmGrouped 继承的形状等于底层主循环。
  - 用 64×64×16 FP64 Rank2K 分块核对同一基类成员也由 Rank2KGrouped 公开。
  - CUDA 目标架构 `sm_90a`
  - 先修 [base_grouped_gemm.cu](base_grouped_gemm.cu), [device_grouped.cu](../device_grouped.cu), [rank_2k_grouped_device.cu](rank_2k_grouped_device.cu)

- [ ] [Rank2K::ThreadblockShape · 从秩 2K 设备接口取得 CTA 分块](rank_2k_threadblock_shape.cu)
  - `Rank2K::ThreadblockShape` 转发设备 Rank2K 配置的 M、N、K 分块形状。
  - 用 FP64 列主序的 32×32×16 分块验证公开类型，按向上取整计算 129×65 矩阵的 15 个逻辑输出 tile。
  - CUDA 目标架构 `sm_90a`
  - 先修 [rank_2k.cu](rank_2k.cu)

- [ ] [MmaMultistage::Policy · 读取 CTA 主循环的乘加策略](mma_multistage_policy.cu)
  - `MmaMultistage::Policy` 读取 CTA 主循环的乘加策略
  - 核对主循环公开的 Policy 与 DefaultMmaCore 选出的 MmaPolicy 完全相同，并核对其中的 warp 乘加算子。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_multistage.cu](mma_multistage.cu), [default_mma_core_mma_policy.cu](default_mma_core_mma_policy.cu)

- [ ] [MmaPipelined::Policy · 读取 CTA 主循环的乘加策略](mma_pipelined_policy.cu)
  - `MmaPipelined::Policy` 读取 CTA 主循环的乘加策略
  - 核对主循环公开的 Policy 与 DefaultMmaCore 选出的 MmaPolicy 完全相同，并核对其中的 warp 乘加算子。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_pipelined.cu](mma_pipelined.cu), [default_mma_core_mma_policy.cu](default_mma_core_mma_policy.cu)

- [ ] [DefaultMma::IteratorB · 从默认 MMA 配置读取全局 B 迭代器](default_mma_iterator_b.cu)
  - `DefaultMma::IteratorB` 从架构、布局和对齐参数生成的默认配置公开 B 输入迭代器。
  - SM80 FP16 配置使用每次八个元素的 B 访问，并核对输入迭代器的 TensorCoord 类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma.cu](default_mma.cu), [matrix_coord.cpp](../../layout/matrix_coord.cpp)

- [ ] [MmaPipelined::IteratorB · 取得 CTA 主循环的全局 B 输入迭代器](mma_pipelined_iterator_b.cu)
  - `MmaPipelined::IteratorB` 主循环公开构造时传入的全局 B 输入迭代器类型。
  - 核对默认配置选出的 B 迭代器与实际主循环公开的类型一致，以及 B 的元素类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_pipelined.cu](mma_pipelined.cu), [default_mma_iterator_b.cu](default_mma_iterator_b.cu)

- [ ] [MmaMultistage::IteratorB · 取得 CTA 主循环的全局 B 输入迭代器](mma_multistage_iterator_b.cu)
  - `MmaMultistage::IteratorB` 主循环公开构造时传入的全局 B 输入迭代器类型。
  - 核对默认配置选出的 B 迭代器与实际主循环公开的类型一致，以及 B 的元素类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_multistage.cu](mma_multistage.cu), [default_mma_iterator_b.cu](default_mma_iterator_b.cu), [mma_pipelined_iterator_b.cu](mma_pipelined_iterator_b.cu)

- [ ] [DefaultGemmConfiguration::WarpShape · 读取默认配置的warp 的 MNK 分块](default_gemm_configuration_warp_shape.cu)
  - `DefaultGemmConfiguration::WarpShape` 读取默认配置的warp 的 MNK 分块
  - 核对 SM80 SIMT FP32 与 TensorOp FP16 的实际默认形状。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_gemm_configuration.cu](default_gemm_configuration.cu), [op_class_simt.cu](../op_class_simt.cu), [gemm_shape.cu](../gemm_shape.cu)

- [ ] [DefaultMmaCore::WarpShape · 读取经典主循环配置的warp 的 MNK 分块](default_mma_core_warp_shape.cu)
  - `DefaultMmaCore::WarpShape` 读取经典主循环配置的warp 的 MNK 分块
  - 核对普通行列主序与 32 元素交错的 SM75、SM80 整数矩阵乘配置，公开形状等于实例化传入的类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_core.cu](default_mma_core.cu), [columnmajorinterleaved.cpp](../../layout/columnmajorinterleaved.cpp), [rowmajorinterleaved.cpp](../../layout/rowmajorinterleaved.cpp), [op_saturate.cu](../op_saturate.cu)

- [ ] [BaseGrouped::WarpShape · 读取分组设备包装器的warp 的 MNK 分块](base_grouped_warp_shape.cu)
  - `BaseGrouped::WarpShape` 读取分组设备包装器的warp 的 MNK 分块
  - 核对 FP16 GemmGrouped 与 FP64 Rank2KGrouped 均从 kernel 转发相应的形状。
  - CUDA 目标架构 `sm_90a`
  - 先修 [base_grouped_threadblock_shape.cu](base_grouped_threadblock_shape.cu)

- [ ] [DefaultGemmConfiguration::InstructionShape · 读取默认配置的单条乘加指令的 MNK 分块](default_gemm_configuration_instruction_shape.cu)
  - `DefaultGemmConfiguration::InstructionShape` 读取默认配置的单条乘加指令的 MNK 分块
  - 核对 SM80 SIMT FP32 与 TensorOp FP16 的实际默认形状。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_gemm_configuration.cu](default_gemm_configuration.cu), [op_class_simt.cu](../op_class_simt.cu), [gemm_shape.cu](../gemm_shape.cu)

- [ ] [DefaultMmaCore::InstructionShape · 读取经典主循环配置的单条乘加指令的 MNK 分块](default_mma_core_instruction_shape.cu)
  - `DefaultMmaCore::InstructionShape` 读取经典主循环配置的单条乘加指令的 MNK 分块
  - 核对普通行列主序与 32 元素交错的 SM75、SM80 整数矩阵乘配置，公开形状等于实例化传入的类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_core.cu](default_mma_core.cu), [columnmajorinterleaved.cpp](../../layout/columnmajorinterleaved.cpp), [rowmajorinterleaved.cpp](../../layout/rowmajorinterleaved.cpp), [op_saturate.cu](../op_saturate.cu)

- [ ] [BaseGrouped::InstructionShape · 读取分组设备包装器的单条乘加指令的 MNK 分块](base_grouped_instruction_shape.cu)
  - `BaseGrouped::InstructionShape` 读取分组设备包装器的单条乘加指令的 MNK 分块
  - 核对 FP16 GemmGrouped 与 FP64 Rank2KGrouped 均从 kernel 转发相应的形状。
  - CUDA 目标架构 `sm_90a`
  - 先修 [base_grouped_threadblock_shape.cu](base_grouped_threadblock_shape.cu)

- [ ] [OpMultiplyAddFastF32 · 选择 TF32 组合实现 FP32 TensorOp 乘加](op_multiply_add_fast_f32.cu)
  - `OpMultiplyAddFastF32` 选择 TF32 组合实现 FP32 TensorOp 乘加
  - 用 FP32 操作数构造 warp 运算，确认数学运算标签与 fast FP32 一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_tensor_op.cu](default_mma_tensor_op.cu)
