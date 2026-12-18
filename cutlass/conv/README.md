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

- [ ] [ImplicitGemmConvolution::ElementCompute · 读取前向卷积的尾处理计算类型](implicit_conv_element_compute.cu)
  - `ImplicitGemmConvolution::ElementCompute` 设备卷积包装器转发内核的尾处理计算类型.
  - 固定卷积输入和输出格式, 分别选择 FP16 和 FP32 尾处理计算, 验证设备包装器暴露对应类型.
  - CUDA 目标架构 `sm_80`
  - 先修 [implicit_conv.cu](implicit_conv.cu), [linear_relu_element_compute.cu](../epilogue/linear_relu_element_compute.cu)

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

- [ ] [TensorNCxHWx · 交错存储卷积激活的通道](tensor_ncxhwx.cpp)
  - `TensorNCxHWx` 输入坐标按 N、H、W、C 给出. 将 C 拆成组号和组内通道, 按 N、通道组、H、W、组内通道存储.
  - 用 packed 核对每个坐标的偏移并验证完整覆盖. 再用显式步长检查通道跨组和含填充的偏移.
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

- [ ] [TensorKCSRT · 标记三维卷积滤波器梯度布局](tensor_kcsrt.cpp)
  - `TensorKCSRT` 以标签选择嵌套步长 (K,(C,S,R,T),0)，其中 C 连续，最后的坐标兼容批次维。
  - 从标签导出步长，核对五维滤波器末元素、相邻 K 和相邻 C 的地址。
  - 先修 [tag_stride_c.cpp](../layout/tag_stride_c.cpp), [make_layout.cpp](../../cute/layout/make_layout.cpp), [make_stride.cpp](../../cute/layout/make_stride.cpp), [make_coord.cpp](../../cute/tensor/make_coord.cpp)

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

- [ ] [ConvProblemShape · 描述任意空间秩的卷积并计算张量边界](conv_problem_shape.cpp)
  - `ConvProblemShape` 描述任意空间秩的卷积并计算张量边界
  - 二维输入为 N=2、H=7、W=9，使用两轴步幅 2。检查输出张量的 P=4、Q=5 和 K=16。
  - 先修 [mode.cpp](mode.cpp), [operator.cpp](operator.cpp)

- [ ] [size_A · 读取正向卷积输入激活 NHWC的存储跨度](conv_size_a.cpp)
  - `size_A` 读取正向卷积输入激活 NHWC的存储跨度
  - 使用紧凑布局构造问题，核对该卷积操作数的存储跨度等于各轴长度乘积。分配单位为元素。
  - 先修 [conv_problem_shape.cpp](conv_problem_shape.cpp), [mode.cpp](mode.cpp), [operator.cpp](operator.cpp)

- [ ] [size_B · 读取正向卷积滤波器 KRSC的存储跨度](conv_size_b.cpp)
  - `size_B` 读取正向卷积滤波器 KRSC的存储跨度
  - 使用紧凑布局构造问题，核对该卷积操作数的存储跨度等于各轴长度乘积。分配单位为元素。
  - 先修 [conv_problem_shape.cpp](conv_problem_shape.cpp), [mode.cpp](mode.cpp), [operator.cpp](operator.cpp)

- [ ] [size_C · 读取正向卷积输出 NPQK的存储跨度](conv_size_c.cpp)
  - `size_C` 读取正向卷积输出 NPQK的存储跨度
  - 使用紧凑布局构造问题，核对该卷积操作数的存储跨度等于各轴长度乘积。分配单位为元素。
  - 先修 [conv_problem_shape.cpp](conv_problem_shape.cpp), [mode.cpp](mode.cpp), [operator.cpp](operator.cpp)

- [ ] [RankT · 从空间维度得到卷积操作数的张量秩](conv_tensor_rank.cpp)
  - `RankT` 从空间维度得到卷积操作数的张量秩
  - 二维卷积张量秩为 4，三维卷积张量秩为 5。两者都包含 batch 或输出通道，以及输入通道维度。
  - 先修 [conv_problem_shape.cpp](conv_problem_shape.cpp), [operator.cpp](operator.cpp)

- [ ] [TensorNHWCShape · 在编译期记录 N、H、W、C 各轴大小](tensor_nhwc_shape.cpp)
  - `TensorNHWCShape` 在编译期记录 N、H、W、C 各轴大小
  - 核对 N×H×W 共有 24 个位置，每个位置含 8 个通道，总共 192 个元素。
  - 先修 无

- [ ] [TensorNHWC::TensorCoord · 读取逻辑坐标类型](tensor_nhwc_tensor_coord.cpp)
  - `TensorNHWC::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 核对布局提供 4 维张量坐标类型。
  - 先修 [tensor_nhwc.cpp](tensor_nhwc.cpp), [tensor4d_coord.cpp](tensor4d_coord.cpp)

- [ ] [TensorNDHWC::TensorCoord · 读取逻辑坐标类型](tensor_ndhwc_tensor_coord.cpp)
  - `TensorNDHWC::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 核对布局提供 5 维张量坐标类型。
  - 先修 [tensor_ndhwc.cpp](tensor_ndhwc.cpp), [tensor5d_coord.cpp](tensor5d_coord.cpp)

- [ ] [StridedDgradIdentityThreadblockSwizzle · 按步幅余类安排输入梯度的 CTA](strided_dgrad_swizzle.cu)
  - `StridedDgradIdentityThreadblockSwizzle` 按步幅余类安排输入梯度的 CTA
  - 对 7×9 输入和 2×2 步幅，四个起点余类各占两个 M tile。N 轴按输入通道分块。
  - CUDA 目标架构 `sm_90a`
  - 先修 [conv2d_size.cpp](conv2d_size.cpp), [mode.cpp](mode.cpp), [operator.cpp](operator.cpp)

- [ ] [DepthwiseDirect2dConvIdentityThreadblockSwizzle · 按深度卷积的通道分组安排 CTA](depthwise_direct_swizzle.cu)
  - `DepthwiseDirect2dConvIdentityThreadblockSwizzle` 按深度卷积的通道分组安排 CTA
  - 直接卷积 swizzle 将 M 轴网格固定为 1。32 个输出通道以每块 8 个切成 4 块。
  - CUDA 目标架构 `sm_90a`
  - 先修 [conv2d_size.cpp](conv2d_size.cpp), [mode.cpp](mode.cpp), [operator.cpp](operator.cpp)

- [ ] [Conv2dFpropActivationTileAccessIteratorAnalytic · 激活解析迭代器的适用条件](activation_iterator_analytic.cu)
  - `Conv2dFpropActivationTileAccessIteratorAnalytic` 激活解析迭代器的适用条件
  - 检查 8 元素向量访问要求输入通道可整除 8。
  - CUDA 目标架构 `sm_90a`
  - 先修 [conv2d_size.cpp](conv2d_size.cpp), [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [status.cpp](../gemm/status.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [can_implement.cu](../gemm/can_implement.cu), [mode.cpp](mode.cpp), [half_t.cpp](../numeric/half_t.cpp), [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp), [pitch_linear_stripmined_thread_map.cpp](../transform/pitch_linear_stripmined_thread_map.cpp)

- [ ] [Conv2dFpropActivationTileAccessIteratorAnalytic::ThreadMap · 取回卷积激活迭代器的线程映射](activation_iterator_analytic_thread_map.cu)
  - `Conv2dFpropActivationTileAccessIteratorAnalytic::ThreadMap` 取回卷积激活迭代器的线程映射
  - 从激活迭代器读取公开类型 ThreadMap，核对它与构造时传入的线程图类型相同。
  - CUDA 目标架构 `sm_90a`
  - 先修 [activation_iterator_analytic.cu](activation_iterator_analytic.cu)

- [ ] [Conv2dFpropActivationTileAccessIteratorAnalytic::AccessType · 读取激活迭代器的单次访问类型](activation_iterator_analytic_access_type.cu)
  - `Conv2dFpropActivationTileAccessIteratorAnalytic::AccessType` 读取激活迭代器的单次访问类型。
  - 线程图为每线程安排八个 FP16 元素。默认一次访问八个元素，显式使用四元素类型时拆成两次访问。
  - CUDA 目标架构 `sm_90a`
  - 先修 [activation_iterator_analytic_thread_map.cu](activation_iterator_analytic_thread_map.cu), [tile_access_iterator_access_type.cu](../transform/tile_access_iterator_access_type.cu)

- [ ] [Conv2dFpropActivationTileAccessIteratorOptimized · 激活预计算迭代器的适用条件](activation_iterator_optimized.cu)
  - `Conv2dFpropActivationTileAccessIteratorOptimized` 激活预计算迭代器的适用条件
  - 检查 8 元素向量访问要求输入通道可整除 8。优化迭代器限制滤波器两轴均不超过 32。
  - CUDA 目标架构 `sm_90a`
  - 先修 [conv2d_size.cpp](conv2d_size.cpp), [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [status.cpp](../gemm/status.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [can_implement.cu](../gemm/can_implement.cu), [mode.cpp](mode.cpp), [half_t.cpp](../numeric/half_t.cpp), [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp), [pitch_linear_stripmined_thread_map.cpp](../transform/pitch_linear_stripmined_thread_map.cpp)

- [ ] [Conv2dFpropActivationTileAccessIteratorOptimized::ThreadMap · 取回卷积激活迭代器的线程映射](activation_iterator_optimized_thread_map.cu)
  - `Conv2dFpropActivationTileAccessIteratorOptimized::ThreadMap` 取回卷积激活迭代器的线程映射
  - 从激活迭代器读取公开类型 ThreadMap，核对它与构造时传入的线程图类型相同。
  - CUDA 目标架构 `sm_90a`
  - 先修 [activation_iterator_optimized.cu](activation_iterator_optimized.cu)

- [ ] [Conv2dFpropActivationTileAccessIteratorOptimized::AccessType · 读取激活迭代器的单次访问类型](activation_iterator_optimized_access_type.cu)
  - `Conv2dFpropActivationTileAccessIteratorOptimized::AccessType` 读取激活迭代器的单次访问类型。
  - 线程图为每线程安排八个 FP16 元素。默认一次访问八个元素，显式使用四元素类型时拆成两次访问。
  - CUDA 目标架构 `sm_90a`
  - 先修 [activation_iterator_optimized_thread_map.cu](activation_iterator_optimized_thread_map.cu), [tile_access_iterator_access_type.cu](../transform/tile_access_iterator_access_type.cu)

- [ ] [Conv2dFpropFilterTileAccessIteratorAnalytic · 滤波器解析迭代器的适用条件](filter_iterator_analytic.cu)
  - `Conv2dFpropFilterTileAccessIteratorAnalytic` 滤波器解析迭代器的适用条件
  - 检查滤波器的连续通道维度满足 8 元素向量访问。
  - CUDA 目标架构 `sm_90a`
  - 先修 [conv2d_size.cpp](conv2d_size.cpp), [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [status.cpp](../gemm/status.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [can_implement.cu](../gemm/can_implement.cu), [mode.cpp](mode.cpp), [half_t.cpp](../numeric/half_t.cpp), [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp), [pitch_linear_stripmined_thread_map.cpp](../transform/pitch_linear_stripmined_thread_map.cpp)

- [ ] [Conv2dFpropFilterTileAccessIteratorAnalytic::ThreadMap · 取回卷积滤波器迭代器的线程映射](filter_iterator_analytic_thread_map.cu)
  - `Conv2dFpropFilterTileAccessIteratorAnalytic::ThreadMap` 取回卷积滤波器迭代器的线程映射
  - 从滤波器迭代器读取公开类型 ThreadMap，核对它与构造时传入的线程图类型相同。
  - CUDA 目标架构 `sm_90a`
  - 先修 [filter_iterator_analytic.cu](filter_iterator_analytic.cu)

- [ ] [Conv2dFpropFilterTileAccessIteratorAnalytic::AccessType · 读取滤波器迭代器的单次访问类型](filter_iterator_analytic_access_type.cu)
  - `Conv2dFpropFilterTileAccessIteratorAnalytic::AccessType` 读取滤波器迭代器的单次访问类型。
  - 线程图为每线程安排八个 FP16 元素。默认一次访问八个元素，显式使用四元素类型时拆成两次访问。
  - CUDA 目标架构 `sm_90a`
  - 先修 [filter_iterator_analytic_thread_map.cu](filter_iterator_analytic_thread_map.cu), [tile_access_iterator_access_type.cu](../transform/tile_access_iterator_access_type.cu)

- [ ] [Conv2dFpropFilterTileAccessIteratorOptimized · 滤波器预计算迭代器的适用条件](filter_iterator_optimized.cu)
  - `Conv2dFpropFilterTileAccessIteratorOptimized` 滤波器预计算迭代器的适用条件
  - 检查滤波器的连续通道维度满足 8 元素向量访问。优化路径对滤波器 NHWC 布局执行同样的向量对齐检查。
  - CUDA 目标架构 `sm_90a`
  - 先修 [conv2d_size.cpp](conv2d_size.cpp), [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [status.cpp](../gemm/status.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [can_implement.cu](../gemm/can_implement.cu), [mode.cpp](mode.cpp), [half_t.cpp](../numeric/half_t.cpp), [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp), [pitch_linear_stripmined_thread_map.cpp](../transform/pitch_linear_stripmined_thread_map.cpp)

- [ ] [Conv2dFpropFilterTileAccessIteratorOptimized::ThreadMap · 取回卷积滤波器迭代器的线程映射](filter_iterator_optimized_thread_map.cu)
  - `Conv2dFpropFilterTileAccessIteratorOptimized::ThreadMap` 取回卷积滤波器迭代器的线程映射
  - 从滤波器迭代器读取公开类型 ThreadMap，核对它与构造时传入的线程图类型相同。
  - CUDA 目标架构 `sm_90a`
  - 先修 [filter_iterator_optimized.cu](filter_iterator_optimized.cu)

- [ ] [Conv2dFpropFilterTileAccessIteratorOptimized::AccessType · 读取滤波器迭代器的单次访问类型](filter_iterator_optimized_access_type.cu)
  - `Conv2dFpropFilterTileAccessIteratorOptimized::AccessType` 读取滤波器迭代器的单次访问类型。
  - 线程图为每线程安排八个 FP16 元素。默认一次访问八个元素，显式使用四元素类型时拆成两次访问。
  - CUDA 目标架构 `sm_90a`
  - 先修 [filter_iterator_optimized_thread_map.cu](filter_iterator_optimized_thread_map.cu), [tile_access_iterator_access_type.cu](../transform/tile_access_iterator_access_type.cu)

- [ ] [cutlass::conv::threadblock::TileIterator · 将访问迭代器封装成线程片段迭代器](conv_tile_iterator.cu)
  - `cutlass::conv::threadblock::TileIterator` 将访问迭代器封装成线程片段迭代器
  - 从 NHWC 激活访问迭代器生成 TileIterator。其片段元素数等于线程图的迭代次数乘向量宽度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [activation_iterator_analytic.cu](activation_iterator_analytic.cu), [gemm_shape.cu](../gemm/gemm_shape.cu), [tensor_nhwc.cpp](tensor_nhwc.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [TileIterator::Fragment · 卷积输入 tile 的线程片段类型](conv_tile_iterator_fragment.cu)
  - `TileIterator::Fragment` 卷积输入 tile 的线程片段类型。
  - 以 64×32 卷积输入 tile 核对每线程片段容量。片段包含每次向量访问的所有 FP16 元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [conv_tile_iterator.cu](conv_tile_iterator.cu), [array.cpp](../numeric/array.cpp)

- [ ] [DefaultConv2dDgrad · 为有步幅的二维输入梯度选择卷积内核](default_dgrad.cu)
  - `DefaultConv2dDgrad` 为有步幅的二维输入梯度选择卷积内核
  - 用 FP16 输入和 FP32 累加配置实例化卷积内核，静态检查生成结果的 Dgrad 运算方向。令步幅支持为 kStrided，并使用对应的 CTA 映射。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [linear_combination.cu](../gemm/linear_combination.cu), [tensor_op.cu](../gemm/tensor_op.cu), [op_multiply_add.cu](../gemm/op_multiply_add.cu), [sm80.cpp](../gemm/sm80.cpp), [strided_dgrad_swizzle.cu](strided_dgrad_swizzle.cu), [tensor_nhwc.cpp](tensor_nhwc.cpp), [operator.cpp](operator.cpp), [stride_support.cpp](stride_support.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [DefaultConv2dWgrad · 为二维滤波器梯度选择卷积内核](default_wgrad.cu)
  - `DefaultConv2dWgrad` 为二维滤波器梯度选择卷积内核
  - 用 FP16 输入和 FP32 累加配置实例化卷积内核，静态检查生成结果的 Wgrad 运算方向。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](identity_swizzle.cu), [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [linear_combination.cu](../gemm/linear_combination.cu), [tensor_op.cu](../gemm/tensor_op.cu), [op_multiply_add.cu](../gemm/op_multiply_add.cu), [sm80.cpp](../gemm/sm80.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [operator.cpp](operator.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [DefaultConv2dGroupFprop · 区分单组和多组的正向卷积内核](default_group_fprop.cu)
  - `DefaultConv2dGroupFprop` 区分单组和多组的正向卷积内核
  - 用 FP16 输入和 FP32 累加配置实例化卷积内核，静态检查生成结果的 Fprop 运算方向。检查单组和多组调度产生不同内核类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](identity_swizzle.cu), [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [linear_combination.cu](../gemm/linear_combination.cu), [tensor_op.cu](../gemm/tensor_op.cu), [op_multiply_add.cu](../gemm/op_multiply_add.cu), [sm80.cpp](../gemm/sm80.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [group_mode.cpp](group_mode.cpp), [operator.cpp](operator.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [DefaultConv2dFpropFusion · 实例化二维卷积的融合主循环](default_fprop_fusion.cu)
  - `DefaultConv2dFpropFusion` 实例化二维卷积的融合主循环
  - 用 FP16 输入和 FP32 累加配置实例化卷积内核，静态检查生成结果的 Fprop 运算方向。在主循环中携带单独的缩放及偏置布局。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](identity_swizzle.cu), [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [linear_combination.cu](../gemm/linear_combination.cu), [tensor_op.cu](../gemm/tensor_op.cu), [op_multiply_add.cu](../gemm/op_multiply_add.cu), [sm80.cpp](../gemm/sm80.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [operator.cpp](operator.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [DefaultConv2dWgradFusion · 实例化二维卷积的融合主循环](default_wgrad_fusion.cu)
  - `DefaultConv2dWgradFusion` 实例化二维卷积的融合主循环
  - 用 FP16 输入和 FP32 累加配置实例化卷积内核，静态检查生成结果的 Wgrad 运算方向。在主循环中携带单独的缩放及偏置布局。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](identity_swizzle.cu), [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [linear_combination.cu](../gemm/linear_combination.cu), [tensor_op.cu](../gemm/tensor_op.cu), [op_multiply_add.cu](../gemm/op_multiply_add.cu), [sm80.cpp](../gemm/sm80.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [operator.cpp](operator.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [DefaultConv3dFpropFusion · 实例化三维卷积的融合主循环](default_conv3d_fprop_fusion.cu)
  - `DefaultConv3dFpropFusion` 实例化三维卷积的融合主循环
  - 用 FP16 输入和 FP32 累加配置实例化卷积内核，静态检查生成结果的 Fprop 运算方向。在主循环中携带单独的缩放及偏置布局。
  - CUDA 目标架构 `sm_90a`
  - 先修 [identity_swizzle.cu](identity_swizzle.cu), [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [linear_combination.cu](../gemm/linear_combination.cu), [tensor_op.cu](../gemm/tensor_op.cu), [op_multiply_add.cu](../gemm/op_multiply_add.cu), [sm80.cpp](../gemm/sm80.cpp), [tensor_ndhwc.cpp](tensor_ndhwc.cpp), [operator.cpp](operator.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [ImplicitGemmConvolutionFusion · 包装带主循环融合的卷积设备接口](implicit_gemm_conv_fusion.cu)
  - `ImplicitGemmConvolutionFusion` 包装带主循环融合的卷积设备接口
  - 由滤波器梯度卷积内核构造设备适配层。核对适配层报告的运算方向及内核 Arguments 类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_wgrad_fusion.cu](default_wgrad_fusion.cu), [identity_swizzle.cu](identity_swizzle.cu), [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [linear_combination.cu](../gemm/linear_combination.cu), [tensor_op.cu](../gemm/tensor_op.cu), [op_multiply_add.cu](../gemm/op_multiply_add.cu), [sm80.cpp](../gemm/sm80.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [operator.cpp](operator.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [DefaultDepthwiseDirect2dConvFprop · 选择固定步幅和膨胀的直接深度卷积内核](default_depthwise_direct_fprop.cu)
  - `DefaultDepthwiseDirect2dConvFprop` 选择固定步幅和膨胀的直接深度卷积内核
  - 以 3×3 滤波器、步幅与膨胀均为 1 实例化 SIMT 内核。验证 8×8 的输出 tile 需要 10×10 的输入覆盖。
  - CUDA 目标架构 `sm_90a`
  - 先修 [depthwise_direct_swizzle.cu](depthwise_direct_swizzle.cu), [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [linear_combination.cu](../gemm/linear_combination.cu), [matrix_shape.cpp](../layout/matrix_shape.cpp), [op_multiply_add.cu](../gemm/op_multiply_add.cu), [scale_type.cu](../gemm/scale_type.cu), [sm60_arch_tag.cpp](../arch/sm60_arch_tag.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [tensor_nhwc_shape.cpp](tensor_nhwc_shape.cpp), [operator.cpp](operator.cpp), [stride_support.cpp](stride_support.cpp), [half_t.cpp](../numeric/half_t.cpp), [op_class_simt.cu](../gemm/op_class_simt.cu)

- [ ] [DirectConvolution · 构造直接卷积的设备侧适配类型](direct_convolution.cu)
  - `DirectConvolution` 构造直接卷积的设备侧适配类型
  - 将具体的深度卷积内核交给 DirectConvolution，核对适配层的内核类型保持一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_depthwise_direct_fprop.cu](default_depthwise_direct_fprop.cu), [depthwise_direct_swizzle.cu](depthwise_direct_swizzle.cu), [gemm_shape.cu](../gemm/gemm_shape.cu), [iterator_algorithm.cpp](iterator_algorithm.cpp), [linear_combination.cu](../gemm/linear_combination.cu), [matrix_shape.cpp](../layout/matrix_shape.cpp), [op_multiply_add.cu](../gemm/op_multiply_add.cu), [scale_type.cu](../gemm/scale_type.cu), [sm60_arch_tag.cpp](../arch/sm60_arch_tag.cpp), [tensor_nhwc.cpp](tensor_nhwc.cpp), [tensor_nhwc_shape.cpp](tensor_nhwc_shape.cpp), [stride_support.cpp](stride_support.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [conv::collective::CollectiveBuilder · 由卷积方向和布局生成 SM100 集体主循环](conv_collective_builder.cu)
  - `conv::collective::CollectiveBuilder` 由卷积方向和布局生成 SM100 集体主循环
  - 传入 NDHWC、三维输入梯度和 tile 形状，将尾处理共享内存作为自动级数计算的预留空间。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](../gemm/collective_builder.cu), [epilogue_schedule.cu](../gemm/epilogue_schedule.cu), [epilogue_tile.cu](../gemm/epilogue_tile.cu), [kernel_schedule.cu](../gemm/kernel_schedule.cu), [tensor_op.cu](../gemm/tensor_op.cu), [shape.cpp](../../cute/layout/shape.cpp), [stage_count.cu](../gemm/stage_count.cu), [tensor_ndhwc.cpp](tensor_ndhwc.cpp), [operator.cpp](operator.cpp), [half_t.cpp](../numeric/half_t.cpp), [sm100.cpp](../gemm/sm100.cpp)

- [ ] [ConvUniversal · 组装三维输入梯度的 CUTLASS 3.x 卷积内核](conv_universal.cu)
  - `ConvUniversal` 组装三维输入梯度的 CUTLASS 3.x 卷积内核
  - 组合问题形状、主循环和尾处理，检查 Kernel 的 Arguments 类型可以实例化。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](../gemm/collective_builder.cu), [conv_problem_shape.cpp](conv_problem_shape.cpp), [epilogue_schedule.cu](../gemm/epilogue_schedule.cu), [epilogue_tile.cu](../gemm/epilogue_tile.cu), [kernel_schedule.cu](../gemm/kernel_schedule.cu), [tensor_op.cu](../gemm/tensor_op.cu), [shape.cpp](../../cute/layout/shape.cpp), [stage_count.cu](../gemm/stage_count.cu), [tensor_ndhwc.cpp](tensor_ndhwc.cpp), [conv_collective_builder.cu](conv_collective_builder.cu), [operator.cpp](operator.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [ConvUniversal::StrideC · 核对三维卷积 C 的内核步长](conv_universal_stride_c.cu)
  - `ConvUniversal::StrideC` 公开卷积尾处理用来访问 C 的步长类型.
  - 用 SM100 三维 Dgrad 检查内核公开的 C 步长与尾处理参数字段类型一致.
  - CUDA 目标架构 `sm_100a`
  - 先修 [conv_universal.cu](conv_universal.cu)

- [ ] [ConvUniversal::StrideD · 核对三维卷积 D 的内核步长](conv_universal_stride_d.cu)
  - `ConvUniversal::StrideD` 公开卷积尾处理用来访问 D 的步长类型.
  - 用 SM100 三维 Dgrad 检查内核公开的 D 步长与尾处理参数字段类型一致.
  - CUDA 目标架构 `sm_100a`
  - 先修 [conv_universal.cu](conv_universal.cu)

- [ ] [ConvUniversalAdapter · 为 CUTLASS 3.x 卷积内核生成设备调用入口](conv_universal_adapter.cu)
  - `ConvUniversalAdapter` 为 CUTLASS 3.x 卷积内核生成设备调用入口
  - 在模板中核对适配的内核类型和 Dgrad 方向。内核与适配层均使用同一组卷积参数。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](../gemm/collective_builder.cu), [conv_problem_shape.cpp](conv_problem_shape.cpp), [conv_universal.cu](conv_universal.cu), [epilogue_schedule.cu](../gemm/epilogue_schedule.cu), [epilogue_tile.cu](../gemm/epilogue_tile.cu), [kernel_schedule.cu](../gemm/kernel_schedule.cu), [tensor_op.cu](../gemm/tensor_op.cu), [shape.cpp](../../cute/layout/shape.cpp), [stage_count.cu](../gemm/stage_count.cu), [tensor_ndhwc.cpp](tensor_ndhwc.cpp), [conv_collective_builder.cu](conv_collective_builder.cu), [operator.cpp](operator.cpp), [half_t.cpp](../numeric/half_t.cpp)
