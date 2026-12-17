# 卷积尺寸与布局

先用小形状核对张量布局、输出尺寸与 GEMM 映射.

- [ ] [Tensor4DCoord · 用名称读取 NHWC 坐标](tensor4d_coord.cpp)
  - `Tensor4DCoord` 保存 N、H、W、C 四个维度, 按批次、高度、宽度、通道访问.
  - 形状为 2×4×5×3, 宽度为 5, 通道数为 3.
  - 先修 无

- [ ] [TensorNHWC · 计算 NHWC 布局的元素偏移](tensor_nhwc.cpp)
  - `TensorNHWC` 按批次、高度、宽度和通道排列, 紧凑布局中通道轴连续.
  - 对 2×4×5×3, 最后一个元素的偏移为 119. 相邻像素的起点相差 3.
  - 先修 [tensor4d_coord.cpp](tensor4d_coord.cpp)

- [ ] [cutlass::conv::Mode · 选择卷积或互相关模式](mode.cpp)
  - `cutlass::conv::Mode` 用枚举选择滤波器空间轴的遍历方向. 互相关沿原滤波器顺序读取.
  - 两个模式标签可在构造问题尺寸时明确区分.
  - 先修 无

- [ ] [Conv2dProblemSize · 从输入和滤波器计算输出尺寸](conv2d_size.cpp)
  - `Conv2dProblemSize` 用输入、滤波器、填充、步幅和膨胀描述卷积问题. 可在构造时推导输出高宽.
  - 输入 7×9, 滤波器 3×3, 双侧各填 1, 步幅为 2. 输出为 4×5.
  - 先修 [tensor4d_coord.cpp](tensor4d_coord.cpp), [matrix_coord.cpp](../layout/matrix_coord.cpp), [mode.cpp](mode.cpp)

- [ ] [cutlass::conv::Operator · 标识前向和两类反向问题](operator.cpp)
  - `cutlass::conv::Operator` 选定卷积的输出目标, 对应前向输出、输入梯度或权重梯度.
  - 三个计算方向使用不同的标签.
  - 先修 无

- [ ] [implicit_gemm_problem_size · 换算卷积对应的矩阵尺寸](implicit_problem_size.cpp)
  - `implicit_gemm_problem_size` 按卷积计算方向把问题的逻辑轴折叠为 GEMM 的 M、N、K.
  - 前向例子中 M=N批次×P×Q=40, N=8 个输出通道, K=3×3×4=36.
  - 先修 [conv2d_size.cpp](conv2d_size.cpp), [operator.cpp](operator.cpp), [gemm_coord.cpp](../layout/gemm_coord.cpp)

- [ ] [IteratorAlgorithm · 选择卷积迭代器策略](iterator_algorithm.cpp)
  - `IteratorAlgorithm` 解析策略逐项按坐标计算位置, 优化策略使用预计算状态且有适用条件.
  - 解析、优化以及固定步长和膨胀率对应各自的迭代器策略.
  - 先修 无

- [ ] [GemmIdentityThreadblockSwizzle · 将网格映射到输出块](identity_swizzle.cu)
  - `GemmIdentityThreadblockSwizzle` 从矩阵与分块尺寸得到网格形状. 每个网格维度对应一组块坐标.
  - 9×5 的输出按 4×4 分块得到 3×2, 第三轴为 1.
  - 先修 [gemm_coord.cpp](../layout/gemm_coord.cpp)

- [ ] [DefaultConv2dFprop · 生成前向卷积的内核类型](default_fprop.cu)
  - `DefaultConv2dFprop` 由张量布局、目标架构、各层块形状和迭代策略选择前向卷积内核.
  - 核对所选内核为前向, 使用解析迭代器.
  - 先修 [tensor_nhwc.cpp](tensor_nhwc.cpp), [operator.cpp](operator.cpp), [iterator_algorithm.cpp](iterator_algorithm.cpp), [identity_swizzle.cu](identity_swizzle.cu), [gemm_shape.cu](../gemm/gemm_shape.cu), [op_multiply_add.cu](../gemm/op_multiply_add.cu), [sm80.cpp](../gemm/sm80.cpp), [tensor_op.cu](../gemm/tensor_op.cu), [linear_combination.cu](../gemm/linear_combination.cu)

- [ ] [ImplicitGemmConvolution · 把卷积内核包装成设备调用接口](implicit_conv.cu)
  - `ImplicitGemmConvolution` 接收内核类型并提供参数检查与设备端执行入口.
  - 包装后保持 NHWC 输入和前向计算方向. 只验证类型.
  - 先修 [default_fprop.cu](default_fprop.cu)

- [ ] [cutlass::conv::SplitKMode · 选择卷积分割 K 的写回方式](split_k_mode.cu)
  - `cutlass::conv::SplitKMode` 串行模式依靠 semaphore 协调分片写回. 并行模式保存每个分片的局部累加结果, 供后续归约.
  - 同一个两片卷积问题分别查询 workspace. 串行模式只需一个 semaphore, 并行模式保存两份输出累加器.
  - CUDA 目标架构 `sm_90a`
  - 先修 [implicit_conv.cu](implicit_conv.cu), [get_workspace_size.cu](../gemm/get_workspace_size.cu), [mode.cpp](mode.cpp)

- [ ] [cutlass::reference::device::Conv2d · 运行可核对的二维卷积](reference_conv2d.cu)
  - `cutlass::reference::device::Conv2d` 按卷积算子选择设备参考实现, 接收输入、滤波器和两个输出引用及缩放因子.
  - 对同一个非对称滤波器比较互相关和翻转卷积的输出, 同时验证 alpha 与 beta.
  - CUDA 目标架构 `sm_90a`
  - 先修 [conv2d_size.cpp](conv2d_size.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [operator.cpp](operator.cpp), [device_allocation.cu](../runtime/device_allocation.cu), [tensor_ref.cpp](../layout/tensor_ref.cpp), [status.cpp](../gemm/status.cpp)

- [ ] [TensorCxRSKx · 交错存储卷积滤波器的输入通道](tensor_cxrskx.cpp)
  - `TensorCxRSKx` 将滤波器输入通道拆成分组坐标和组内坐标. 同一输出通道的组内输入通道相邻.
  - 在 16 通道一组的 1×1 滤波器中核对组内、输出通道及跨组地址差.
  - 先修 [tensor4d_coord.cpp](tensor4d_coord.cpp)

- [ ] [cutlass::reorder_convK · 重排交错滤波器的输出通道](reorder_conv_k.cu)
  - `cutlass::reorder_convK` 把卷积滤波器引用映射为交错矩阵, 对映射后的输出通道执行列重排.
  - 1×1 滤波器使用交错宽度 16, 对每个输入通道核对同一组输出通道置换.
  - 先修 [tensor_cxrskx.cpp](tensor_cxrskx.cpp), [reorder_column.cu](../layout/reorder_column.cu)

- [ ] [cutlass::reference::host::Conv2dFprop · 在主机端生成前向卷积参考结果](reference_host_conv2d_fprop.cu)
  - `cutlass::reference::host::Conv2dFprop` 以输入、滤波器和逻辑卷积问题为参数生成参考输出, 并按 alpha、beta 合并已有输出.
  - 用 1×1 滤波器验证每个位置的缩放与累加, 主机参考调用不需要启动设备 kernel.
  - 先修 [reference_conv2d.cu](reference_conv2d.cu), [make_tensor_ref.cpp](../layout/make_tensor_ref.cpp)

- [ ] [implicit_gemm_tensor_c_size · 按卷积方向确定 GEMM 输出大小](implicit_gemm_tensor_c_size.cpp)
  - `implicit_gemm_tensor_c_size` 依据卷积方向选择卷积输出、输入梯度或滤波器梯度的逻辑元素数.
  - 同一卷积问题分别验证 Fprop 的 NPQK、Dgrad 的 NHWC 与 Wgrad 的 KRSC 元素数.
  - 先修 [conv2d_size.cpp](conv2d_size.cpp), [operator.cpp](operator.cpp)

- [ ] [cutlass::conv::GroupMode · 标识 CTA 如何覆盖卷积分组](group_mode.cpp)
  - `cutlass::conv::GroupMode` 选择一个 CTA 计算至多一组，或让一个 CTA 处理多组。
  - kSingleGroup 与 kMultipleGroup 代表不同的 CTA 分工。
  - 先修 无

- [ ] [cutlass::conv::StrideSupport · 选择支持的卷积步长模式](stride_support.cpp)
  - `cutlass::conv::StrideSupport` 将任意步长、单位步长或固定步长交给对应的卷积特化。
  - 通过模板区分是否允许调用方在运行时决定步长。
  - 先修 无

- [ ] [Tensor5DCoord · 表示 NDHWC 坐标](tensor5d_coord.cpp)
  - `Tensor5DCoord` 依次存储批次、深度、高度、宽度和通道，允许通过命名访问器读取或更新各维。
  - 改变深度后核对其位于第 2 个坐标分量，其余维度保持原值。
  - 先修 无

- [ ] [TensorNDHWC · 将五维坐标映射到线性地址](tensor_ndhwc.cpp)
  - `TensorNDHWC` 通道连续布局，深度步长跨过一个高度、宽度与通道构成的平面。
  - 用 2×3×4×5×6 计算连续布局，核对深度和批次步长以及任意坐标的偏移。
  - 先修 [tensor5d_coord.cpp](tensor5d_coord.cpp)

- [ ] [cutlass::make_Coord · 按参数数量生成坐标](make_coord.cpp)
  - `cutlass::make_Coord` 保持分量顺序，并按参数个数推导坐标的维数。
  - 构造三个分量的坐标，按输入顺序核对深度、高度和宽度。
  - 先修 无

- [ ] [Conv3dProblemSize · 绑定三维卷积尺寸](conv3d_size.cpp)
  - `Conv3dProblemSize` 使用 NDHWC 输入、KTRSC 滤波器和 NZPQK 输出定义三维卷积，深度具有单独的填充、步幅和膨胀。
  - 核对输入深度 5、滤波器深度 3、深度填充 1、深度步幅 2 对应输出深度 3。
  - 先修 [tensor5d_coord.cpp](tensor5d_coord.cpp), [make_coord.cpp](make_coord.cpp), [conv2d_size.cpp](conv2d_size.cpp)

- [ ] [cutlass::reference::device::Conv2dWgrad · 运行参考二维梯度卷积](reference_conv2d_wgrad.cu)
  - `cutlass::reference::device::Conv2dWgrad` 以输出梯度和输入激活计算二维滤波器梯度。
  - 使用 2×3 输入和 1×2 滤波器，验证两个权重梯度的独立点积及 alpha/beta。
  - CUDA 目标架构 `sm_90a`
  - 先修 [conv2d_size.cpp](conv2d_size.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [device_allocation.cu](../runtime/device_allocation.cu), [tensor_ref.cpp](../layout/tensor_ref.cpp), [status.cpp](../gemm/status.cpp)

- [ ] [cutlass::reference::device::Conv3dFprop · 运行参考三维前向卷积](reference_conv3d_fprop.cu)
  - `cutlass::reference::device::Conv3dFprop` 对输入体积与滤波器作三维前向卷积。
  - 用深度为 2 的滤波器加权两个输入平面，并核对 alpha/beta 对四个输出元素的作用。
  - CUDA 目标架构 `sm_90a`
  - 先修 [conv3d_size.cpp](conv3d_size.cpp), [tensor_ndhwc.cpp](tensor_ndhwc.cpp), [make_coord.cpp](make_coord.cpp), [device_allocation.cu](../runtime/device_allocation.cu), [tensor_ref.cpp](../layout/tensor_ref.cpp), [status.cpp](../gemm/status.cpp)

- [ ] [cutlass::reference::device::Conv3dDgrad · 运行参考三维梯度卷积](reference_conv3d_dgrad.cu)
  - `cutlass::reference::device::Conv3dDgrad` 用输出梯度和滤波器反推输入体素的梯度。
  - 将四个输出梯度按不同权重分配到两个输入平面，验证两个平面的结果与 alpha/beta。
  - CUDA 目标架构 `sm_90a`
  - 先修 [conv3d_size.cpp](conv3d_size.cpp), [tensor_ndhwc.cpp](tensor_ndhwc.cpp), [make_coord.cpp](make_coord.cpp), [device_allocation.cu](../runtime/device_allocation.cu), [tensor_ref.cpp](../layout/tensor_ref.cpp), [status.cpp](../gemm/status.cpp)

- [ ] [cutlass::reference::device::Conv3dWgrad · 运行参考三维梯度卷积](reference_conv3d_wgrad.cu)
  - `cutlass::reference::device::Conv3dWgrad` 将输出梯度和输入体素的乘积在批次与输出空间上归约，得到滤波器梯度。
  - 分别核对前后两个深度切片的滤波器梯度与 alpha/beta。
  - CUDA 目标架构 `sm_90a`
  - 先修 [conv3d_size.cpp](conv3d_size.cpp), [tensor_ndhwc.cpp](tensor_ndhwc.cpp), [make_coord.cpp](make_coord.cpp), [device_allocation.cu](../runtime/device_allocation.cu), [tensor_ref.cpp](../layout/tensor_ref.cpp), [status.cpp](../gemm/status.cpp)
