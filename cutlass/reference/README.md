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

- [ ] [GettBlockScalingMainloopParams · 给主机参考 GEMM 传入分块缩放](gett_block_scaling_mainloop_params.cu)
  - `GettBlockScalingMainloopParams` 按 A、SfA、B、SfB 的顺序传入操作数和缩放视图. 示例按 A 的 M 和 B 的 N 取各自的缩放因子, 在 K 轴广播.
  - 分别使用 float 操作数和 double 缩放因子, 用标量乘加核对 Gemm3x 写出的每项结果.
  - 先修 [gemm3x.cu](gemm3x.cu), [make_stride.cpp](../../cute/layout/make_stride.cpp)

- [ ] [GettCommandLine · 从轴名解析 GETT 问题](gett_commandline.cpp)
  - `GettCommandLine` parse 从 A、B、C 的轴名交集区分行、列、归约及批次轴. 按各操作数的轴顺序计算连续步长.
  - 为 A 指定 m,k,l, 为 B 指定 n,k,l, 为 C 指定 m,n,l. 核对四类轴的长度与三个张量的步长.
  - print_usage 输出四类选项的说明。
  - 先修 无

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
  - 核对均匀分布、高斯分布和等差序列的参数，以及全零和全一的标签。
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

- [ ] [TensorMSE · 计算平均平方误差](tensor_mse.cpp)
  - `TensorMSE` 按两份逻辑视图的相同坐标计算差值平方, 对全部元素取平均.
  - 相同值的误差为零. 核对差值为 2 和 3 时的平均平方误差, 以及形状不符的返回值.
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp)

- [ ] [TensorGreatestError · 读取最大绝对误差](tensor_greatest_error.cpp)
  - `TensorGreatestError` 在相同范围的两个视图中搜索最大的逐元素绝对误差.
  - 验证两个方向上最大绝对误差均为 3, 并检查形状不符的返回值.
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp)

- [ ] [TensorMRE · 核对固定版本的逐元素误差](tensor_mre.cpp)
  - `TensorMRE` 手册锁定的 CUTLASS 按 abs(lhs - rhs / (rhs + 1e-6)) 计算各元素项, 再取平均.
  - 用同一份非零张量调用, 观察该版本的结果可大于零. 检查不同形状时返回 -1.
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp)

- [ ] [TensorRelativelyEquals · 逐元素验证相对误差容差](tensor_relatively_equals.cpp)
  - `TensorRelativelyEquals` 两个主机视图的范围一致时, 对每个坐标应用相对容差和近零阈值.
  - 相同范围在宽松容差下通过. 缩小容差或改变视图范围后失败.
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp), [relatively_equal.cpp](relatively_equal.cpp)

- [ ] [cutlass::compute_memory_reordering_atom · 按 MMA 线程布局计算存储重排](compute_memory_reordering_atom.cu)
  - `cutlass::compute_memory_reordering_atom` 为混合精度矩阵乘构造 warp 粒度的重排 atom, 以便同一线程连续读取其元素.
  - 核对重排 atom 的地址没有重复或空洞. 沿 K 合并两个 atom 后验证 K 范围加倍.
  - 先修 [bf16.cpp](../numeric/bf16.cpp), [make_layout.cpp](../../cute/layout/make_layout.cpp), [cosize.cpp](../../cute/layout/cosize.cpp), [size.cpp](../../cute/layout/size.cpp), [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [TensorFillRandomSparseMeta · 生成结构化稀疏元数据](tensor_fill_random_sparse_meta.cpp)
  - `TensorFillRandomSparseMeta` 填充 TensorView 中用于描述保留元素位置的稀疏元数据, 每个半字节存放一组模式.
  - 分别检查 2:4 与 1:2 模式生成的编码集合, 并验证填充不覆盖 TensorView 的行尾空隙.
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp)

- [ ] [cutlass::reorder_meta · 为稀疏 MMA 重排元数据](reorder_meta.cu)
  - `cutlass::reorder_meta` 在主机端重排稀疏元数据行，并根据行列奇偶交换 2×2 子块中的位置.
  - 用互不相同的 16 位值核对几个已知映射，再验证整个 32×2 元数据块无重复和遗漏.
  - CUDA 目标架构 `sm_90a`
  - 先修 [tensor_ref.cpp](../layout/tensor_ref.cpp), [gemm_coord.cpp](../layout/gemm_coord.cpp), [row_major.cpp](../layout/row_major.cpp)

- [ ] [cutlass::uncompress · 还原 2:4 稀疏矩阵](uncompress.cu)
  - `cutlass::uncompress` 用元数据记录的保留位置把压缩行还原为稠密行, 被舍弃的坐标填零.
  - 用一字元数据还原 32 个 INT8 元素. 前七组与最后一组使用不同的保留位置.
  - CUDA 目标架构 `sm_90a`
  - 先修 [tensor_ref.cpp](../layout/tensor_ref.cpp), [row_major.cpp](../layout/row_major.cpp), [tensor_fill_random_sparse_meta.cpp](tensor_fill_random_sparse_meta.cpp)

- [ ] [GettBlockScalingEpilogueParams · 装配分块缩放参考尾处理参数](gett_block_scaling_epilogue_params.cu)
  - `GettBlockScalingEpilogueParams` 在参考尾处理中同时绑定 C、D、输出缩放张量 SfD 与全局归一化参数.
  - 构造分离的 D 和 SfD 视图，验证两者接到不同存储并保留归一化常量.
  - CUDA 目标架构 `sm_90a`
  - 先修 [gett_epilogue_params.cu](gett_epilogue_params.cu)

- [ ] [SfStrategy · 选择是否生成输出缩放因子](sf_strategy.cu)
  - `SfStrategy` 参考尾处理用 SfDGen 选择生成输出缩放因子, None 选择直接写出结果.
  - 核对同一类块缩放参考参数可在编译期选择 None 或 SfDGen, 并保留缩放向量宽度.
  - CUDA 目标架构 `sm_90a`
  - 先修 [gett_block_scaling_epilogue_params.cu](gett_block_scaling_epilogue_params.cu)

- [ ] [cutlass::reference::host::TensorForEachLambda · 遍历张量的逻辑坐标](tensor_foreach_lambda.cpp)
  - `cutlass::reference::host::TensorForEachLambda` 按给定 extent 调用 lambda，坐标的最后一维变化最快。
  - 遍历 2×3 坐标，用访问顺序核对六个逻辑位置。
  - 先修 [matrix_coord.cpp](../layout/matrix_coord.cpp)

- [ ] [cutlass::reference::host::TensorFillRandomEllIdx · 生成 ELL 块位置表](tensor_fill_random_ell_idx.cpp)
  - `cutlass::reference::host::TensorFillRandomEllIdx` 为每行生成严格递增的有效块列索引，达到最后一列后用 -1 标记空槽。
  - 为两行各生成四个槽。每行有效索引在 0 到 2 内，后续槽全部为 -1。
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp), [row_major.cpp](../layout/row_major.cpp), [matrix_coord.cpp](../layout/matrix_coord.cpp)

- [ ] [cutlass::uncompress_ell_block_sparse · 将 ELL 块散布到稠密矩阵](uncompress_ell_block_sparse.cu)
  - `cutlass::uncompress_ell_block_sparse` 依据 ELL 表把有效块复制到相应的稠密块列，忽略 -1 空槽，保留未写入的目标位置。
  - 大小为 2×2 的有效块写入末列块，源缓冲区的空槽内容不进入结果。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tensor_fill_random_ell_idx.cpp](tensor_fill_random_ell_idx.cpp), [tensor_ref.cpp](../layout/tensor_ref.cpp), [row_major.cpp](../layout/row_major.cpp)

- [ ] [cutlass::unified_encode_int4b · 重编码打包的 INT4 权重](unified_encode_int4b.cu)
  - `cutlass::unified_encode_int4b` 把正权重的低三位改成与对应负权重一致的查表索引，保留正负的符号位。
  - 检查 {1,-1,2,-2,7,-7,0,-8} 的每个半字节编码，输入仍保留原来的权重。
  - CUDA 目标架构 `sm_90a`
  - 先修 [int4.cpp](../numeric/int4.cpp), [array.cpp](../numeric/array.cpp), [device_allocation.cu](../runtime/device_allocation.cu)

- [ ] [cutlass::pack_scale_fp8 · 生成 INT4 反量化的 FP8 查表值](pack_scale_fp8.cu)
  - `cutlass::pack_scale_fp8` 把每个设备端缩放因子扩成 8 项查找表，输出元素是一组紧凑的 FP8 数值。
  - INT4 使用 -8 至 -1 对应的查找表。检查 0.5 和 2.0 两个缩放因子的全部条目。
  - CUDA 目标架构 `sm_90a`
  - 先修 [int4.cpp](../numeric/int4.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [array.cpp](../numeric/array.cpp), [device_allocation.cu](../runtime/device_allocation.cu)

- [ ] [cutlass::reference::host::compute_gemm · 以独立 C 和 D 计算主机参考矩阵乘](compute_gemm.cu)
  - `cutlass::reference::host::compute_gemm` 在主机按矩阵布局执行点积，可指定初始累加值，并将 alpha 乘积与 beta 残差写入独立输出。示例使用 NVCC 编译固定版本的头文件。
  - 2×2 矩阵用非零初始累加值，核对四个结果，并检查残差矩阵保持原值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [row_major.cpp](../layout/row_major.cpp), [tensor_ref.cpp](../layout/tensor_ref.cpp), [gemm_coord.cpp](../layout/gemm_coord.cpp)

- [ ] [TensorFillRandomUniform · 在主机视图中填充均匀分布数据](tensor_fill_random_uniform.cu)
  - `TensorFillRandomUniform` 以给定种子生成有界随机值，只写入视图的逻辑坐标。可通过 bits 限制小数精度。
  - 用两个相同种子的有填充矩阵核对随机值范围、结果可重复以及行末填充保留。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tensor_view.cpp](../layout/tensor_view.cpp)

- [ ] [TensorFillRandomGaussian · 在主机视图中填充高斯数据](tensor_fill_random_gaussian.cu)
  - `TensorFillRandomGaussian` 以指定种子、均值和标准差填充视图的逻辑元素。
  - 用标准差 0 验证逻辑元素取得均值且行尾填充保留，再以非零标准差检查同种子可复现。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tensor_fill_random_uniform.cu](tensor_fill_random_uniform.cu)

- [ ] [cutlass::reference::device::TensorForEach · 遍历 GPU 张量的逻辑坐标](tensor_for_each_device.cu)
  - `cutlass::reference::device::TensorForEach` 遍历 GPU 张量的逻辑坐标
  - 为 4×8 张量安排一个 warp。回调把每个二维坐标编码到独立槽位，主机逐项核对。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [cutlass::reference::device::gett · 在 GPU 上生成通用张量乘加参考值](gett_device.cu)
  - `cutlass::reference::device::gett` 依据 MNKL 和四种逐轴步长计算 alpha × A × B + beta × C，并写入 D。
  - 在两批 2×2×2 乘加中使用非零 beta，逐个输出与独立标量循环比较。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm3x.cu](gemm3x.cu), [make_stride.cpp](../../cute/layout/make_stride.cpp)
