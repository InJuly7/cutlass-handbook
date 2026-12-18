# 尾处理表达式

先区分输入来源和计算节点, 再把节点装配成参数树.

- [ ] [Sm90ScalarBroadcast · 保存广播常量](scalar_broadcast.cu)
  - `Sm90ScalarBroadcast` 将一个标量作为各位置共用的输入
  - 按值传入 2, 默认标量指针为空.
  - 先修 无

- [ ] [Sm90AccFetch · 读取累加器](acc_fetch.cu)
  - `Sm90AccFetch` 取得累加器值
  - 从累加器取值的叶节点无需额外的标量参数.
  - 先修 无

- [ ] [Sm90SrcFetch · 读取源矩阵](src_fetch.cu)
  - `Sm90SrcFetch` 取得原输出矩阵的值
  - 从源矩阵取值的叶节点无需额外的标量参数.
  - 先修 无

- [ ] [FloatRoundStyle · 数值转换中的舍入方向](round_style.cu)
  - `FloatRoundStyle` 选择舍入方向, 并可要求超出表示范围的数值饱和到有限边界.
  - 区分最近值和朝零. 在设备端把两个有限 FP32 极值转换为 BF16, 比较普通舍入与有限饱和.
  - 先修 [numeric_array_converter.cu](../numeric/numeric_array_converter.cu), [bf16.cpp](../numeric/bf16.cpp)

- [ ] [multiplies · 两个同类型值相乘](multiplies.cpp)
  - `multiplies` 提供可作为模板参数传递的乘法函数对象.
  - 输入 3 和 4 得到 12.
  - 先修 无

- [ ] [Sm90Compute · 描述逐元素计算](sm90_compute.cu)
  - `Sm90Compute` 用运算类型、输出类型、计算类型和舍入方式定义计算节点
  - 乘法节点不需要单独存放标量.
  - 先修 [round_style.cu](round_style.cu), [multiplies.cpp](multiplies.cpp)

- [ ] [homogeneous_multiply_add · 三个同类型值的乘加](multiply_add.cpp)
  - `homogeneous_multiply_add` 函数对象接收 a,b,c 并返回 a × b + c.
  - 输入 3,4,5 得到 17.
  - 先修 无

- [ ] [Sm90EVT · 组装嵌套参数树](sm90_evt.cu)
  - `Sm90EVT` 把计算节点与输入子树组合成表达式
  - 依次绑定 beta、源矩阵和 alpha 乘累加值的子树. 检查参数对象能容纳两个标量.
  - 先修 [scalar_broadcast.cu](scalar_broadcast.cu), [acc_fetch.cu](acc_fetch.cu), [src_fetch.cu](src_fetch.cu), [sm90_compute.cu](sm90_compute.cu), [multiply_add.cpp](multiply_add.cpp)

- [ ] [plus · 逐元素加法](plus.cpp)
  - `plus` 可传给计算节点的二元函数对象.
  - 用两个不同的整数核对操作数顺序.
  - 先修 无

- [ ] [minus · 逐元素减法](minus.cpp)
  - `minus` 可传给计算节点的二元函数对象.
  - 用两个不同的整数核对操作数顺序.
  - 先修 无

- [ ] [Sigmoid · 把输入映射为概率值](sigmoid.cu)
  - `Sigmoid` 对每个值执行 logistic 函数 1 / (1 + exp(-x)).
  - 输入 0 时结果为 0.5, 正负输入的结果分居两侧.
  - 先修 无

- [ ] [Clamp · 限制元素取值范围](clamp.cu)
  - `Clamp` 将低于下界的值替换为下界, 高于上界的值替换为上界.
  - 区间内的值保持原样. 此处使用可精确表示的二进制分数.
  - 先修 无

- [ ] [fast_log · 对正数求自然对数](fast_log.cu)
  - `fast_log` 使用快速自然对数实现. 浮点结果按容差检查.
  - log(1) 接近 0, log(2) 接近 0.693147.
  - 先修 无

- [ ] [Sm90ColBroadcast · 沿列重复同一个行值](col_broadcast.cu)
  - `Sm90ColBroadcast` 把列向量广播到每一列. 步长 (1,0,0) 让 M 轴选择行值, N 轴和批次共用它.
  - 按当前接口依次给出输入类型、计算类型和步长类型. 第 2 行跨两列都读到 30. 这里只验证参数和布局.
  - 先修 [stride_type.cpp](../../cute/layout/stride_type.cpp), [shape.cpp](../../cute/layout/shape.cpp), [make_layout.cpp](../../cute/layout/make_layout.cpp)

- [ ] [to_underlying_arguments · 把调用参数转换成设备参数](underlying.cu)
  - `to_underlying_arguments` 根据问题形状和工作区生成节点执行时读取的 Params. 转换细节取决于具体节点.
  - 列广播节点保留原指针, 并将空指针回退值从 float 转成 double.
  - 先修 [col_broadcast.cu](col_broadcast.cu)

- [ ] [cute::seq · 用类型表示输入节点编号](seq.cpp)
  - `cute::seq` 把一组编译期整数编码为索引序列, 可表示一行有向边.
  - 空序列表示没有前驱, 两个编号表示有两个输入.
  - 先修 [size.cpp](../../cute/layout/size.cpp)

- [ ] [cute::tuple · 组合不同类型的参数](tuple.cpp)
  - `cute::tuple` 按位置存放异构数据, 可以用 get 访问某一项.
  - 元组中的两项分别是整数和浮点数.
  - 先修 [get.cpp](../../cute/layout/get.cpp)

- [ ] [Sm90TopologicalVisitor · 按依赖顺序绑定节点](topological.cu)
  - `Sm90TopologicalVisitor` 用边表为每个节点声明来自先前节点的输入. 节点和边表的条目数要一致.
  - 前两个节点分别取累加器和源矩阵. 最后的减法节点按编号 0,1 接收输入. 只验证参数类型.
  - 先修 [seq.cpp](seq.cpp), [tuple.cpp](tuple.cpp), [acc_fetch.cu](acc_fetch.cu), [src_fetch.cu](src_fetch.cu), [sm90_compute.cu](sm90_compute.cu), [minus.cpp](minus.cpp), [rank.cpp](../../cute/layout/rank.cpp)

- [ ] [atomic_add · 将多个线程的值累加到同一地址](atomic_add.cu)
  - `atomic_add` 以原子方式把输入加到目标指针所指的值上.
  - 一个 warp 每线程加 1, 同步后总和为 32.
  - 先修 无

- [ ] [Sm90ScalarReduction · 把多行多列归约到一个标量](scalar_reduction.cu)
  - `Sm90ScalarReduction` 分别指定寄存器内归约和写到全局内存的原子操作, 参数提供目标地址与归约单位元.
  - 所有行列使用同一个输出地址. 加法的单位元是 0. 这里只检查参数, 不启动归约内核.
  - 先修 [plus.cpp](plus.cpp), [atomic_add.cu](atomic_add.cu), [round_style.cu](round_style.cu), [stride_type.cpp](../../cute/layout/stride_type.cpp), [make_layout.cpp](../../cute/layout/make_layout.cpp)

- [ ] [fusion::LinearCombination · 指定融合尾处理的线性组合](fusion_linear_combination.cu)
  - `fusion::LinearCombination` 为构建器描述 alpha × 乘加结果 + beta × 原输出的融合操作及元素类型.
  - 检查输出采用 half, 计算采用 float. 参数的实际数值由尾处理调用时提供.
  - 先修 [sm90_evt.cu](sm90_evt.cu), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [ReLu · 应用可配置的下界](relu.cu)
  - `ReLu` 把输入压到指定的最小值. 使用默认阈值时为 max(x,0).
  - 负输入被截为 0, 正输入保持. 传入阈值 2 时, 1 被截为 2.
  - 断言 ReLU<float> 与 ReLu<float> 是同一类型，覆盖融合尾处理中的大写别名。
  - 先修 无

- [ ] [GELU · 用误差函数计算 GELU 激活](gelu.cu)
  - `GELU` 用误差函数计算标准 GELU，按 x·Φ(x) 得到输出。
  - 对负值、零和正值计算标量，核对误差函数参考值。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [GELU_taylor · 用双曲正切近似计算 GELU 激活](gelu_taylor.cu)
  - `GELU_taylor` 使用带三次项的 tanh 公式近似标准 GELU。
  - 用独立公式核对五个标量，输入含绝对值为 3 的正负数，以校验三次项。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gelu.cu](gelu.cu)

- [ ] [LinearCombinationRelu · 在线性组合后应用阈值](linear_relu.cu)
  - `LinearCombinationRelu` 将 alpha×累加值和 beta×源值相加, 对结果应用 ReLu.
  - 两元素的线性组合分别是 -2 和 8. 阈值为 0, 最终得到 0 和 8.
  - 先修 [relu.cu](relu.cu), [array.cpp](../numeric/array.cpp)

- [ ] [LinearCombinationRelu::ElementCompute · 取得 ReLU 尾处理计算类型](linear_relu_element_compute.cu)
  - `LinearCombinationRelu::ElementCompute` 公开线性组合和阈值比较的计算元素类型.
  - 将 FP16 输出、FP32 累加与两种计算类型组合, 验证缩放和阈值由计算类型决定.
  - CUDA 目标架构 `sm_80`
  - 先修 [linear_relu.cu](linear_relu.cu), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [LinearCombinationLeakyRelu · 在线性组合后保留负半轴斜率](linear_leaky_relu.cu)
  - `LinearCombinationLeakyRelu` 在线性组合后对负值乘以参数 leaky_alpha, 正值直接通过.
  - 让线性组合生成 -4 和 4, 负半轴斜率设为 0.25, 检查最终值为 -1 和 4.
  - CUDA 目标架构 `sm_75`
  - 先修 [linear_relu.cu](linear_relu.cu)

- [ ] [LinearCombinationLeakyRelu::ElementOutput · 取得 Leaky ReLU 尾处理输出类型](linear_leaky_relu_element_output.cu)
  - `LinearCombinationLeakyRelu::ElementOutput` 公开激活完成并转换后写入的元素类型.
  - 检查两个生成阶段分别处理 64 和 32 个元素时, FP32 运算都以 FP16 写出.
  - CUDA 目标架构 `sm_75`
  - 先修 [linear_leaky_relu.cu](linear_leaky_relu.cu), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [SiLu · 对输入乘上其 sigmoid](silu.cu)
  - `SiLu` 以 x×sigmoid(x) 计算平滑激活.
  - 输入 0 得到 0, 输入 1 的结果等于 sigmoid(1).
  - 先修 [sigmoid.cu](sigmoid.cu)

- [ ] [NumericConverter · 转换一个元素并选择舍入方式](numeric_converter.cu)
  - `NumericConverter` 以目标类型、源类型、舍入模式实例化单元素转换.
  - 同一个非整数 1.75 朝零得到 1, 舍入到最近整数得到 2.
  - 先修 [round_style.cu](round_style.cu)

- [ ] [FloatRoundStyle::round_to_nearest_pzo · 把转换后的零规整为正零](round_to_nearest_pzo.cu)
  - `FloatRoundStyle::round_to_nearest_pzo` 保留最近偶数舍入，同时把零结果的符号位清零。
  - 在主机端核对普通转换保留负零、PZO 规整为正零，负的非零值保持原数值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [numeric_converter.cu](numeric_converter.cu), [round_style.cu](round_style.cu), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [Sm90TmaWarpSpecialized · 设定尾处理的 C/D stage](sm90_tma_dispatch.cu)
  - `Sm90TmaWarpSpecialized` 以类型参数指定尾处理阶段数、片段宽度、共享存储复用及写回时机.
  - 把 D 从两级改为一级. 对比两种策略暴露的阶段数以及保持相同的片段宽度.
  - 先修 无

- [ ] [Sm90RowBroadcast · 沿 M 轴复用同一行参数](row_broadcast.cu)
  - `Sm90RowBroadcast` 每列读取 N 对应的参数, 可通过指针为空时的默认标量处理缺省输入.
  - 由默认 stride 构造参数视图. 核对跨行取同一元素、跨列取不同值, 以及默认为零时节点标记为零.
  - 先修 [col_broadcast.cu](col_broadcast.cu), [underlying.cu](underlying.cu), [make_tensor.cpp](../../cute/tensor/make_tensor.cpp)

- [ ] [LinearCombinationSilu · 对线性组合应用 SiLU 激活](linear_combination_silu.cu)
  - `LinearCombinationSilu` 先计算 alpha 乘累加片段加 beta 乘源片段, 再逐元素应用 SiLU.
  - 同一向量同时包含负、零、正的线性组合结果. 用独立的 sigmoid 表达式核对每项输出.
  - 先修 [silu.cu](silu.cu), [array.cpp](../numeric/array.cpp)

- [ ] [LinearCombinationGeneric · 为线性组合选择通用激活](linear_generic.cu)
  - `LinearCombinationGeneric` 将激活函数模板应用于缩放后的累加值和源值.
  - 使用恒等激活核对两个线性组合的结果, 保留负值与正值.
  - CUDA 目标架构 `sm_80`
  - 先修 [linear_relu.cu](linear_relu.cu), [identity_activation.cu](../numeric/identity_activation.cu)

- [ ] [LinearCombinationGeneric::ElementOutput · 取得通用激活尾处理的输出类型](linear_generic_element_output.cu)
  - `LinearCombinationGeneric::ElementOutput` 公开缩放和激活完成后写入的元素类型.
  - 选择 FP32 计算与 FP16 输出, 核对通用激活和 SiLU 别名都暴露 FP16 输出类型.
  - CUDA 目标架构 `sm_80`
  - 先修 [linear_generic.cu](linear_generic.cu), [linear_combination_silu.cu](linear_combination_silu.cu), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [LinearCombinationGeneric::ElementCompute · 取得通用激活尾处理的计算类型](linear_generic_element_compute.cu)
  - `LinearCombinationGeneric::ElementCompute` 公开缩放与激活运算使用的元素类型.
  - 固定 FP16 输出和 FP32 累加, 切换 FP16 与 FP32 计算, 核对通用算子和 SiLU 别名暴露的类型.
  - CUDA 目标架构 `sm_80`
  - 先修 [linear_generic.cu](linear_generic.cu), [linear_combination_silu.cu](linear_combination_silu.cu), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [LinearCombinationRelu::ElementOutput · 取得 ReLU 尾处理的输出类型](linear_relu_element_output.cu)
  - `LinearCombinationRelu::ElementOutput` 公开线性组合与 ReLU 完成后写入的元素类型.
  - 选择 FP32 累加和计算, 检查尾处理的输出元素仍采用配置的 FP16.
  - CUDA 目标架构 `sm_80`
  - 先修 [linear_relu.cu](linear_relu.cu), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [FusionOperation · 描述尾处理运算能力的默认值](fusion_operation.cu)
  - `FusionOperation` 描述尾处理运算能力的默认值
  - 验证默认元数据没有 C、辅助输出或缩放因子. 验证线性组合开启了 C 输入.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_linear_combination.cu](fusion_linear_combination.cu)

- [ ] [FusionCallbacks · 按调度策略选出回调和形参结构](fusion_callbacks.cu)
  - `FusionCallbacks` 按调度策略选出回调和形参结构
  - 使用相同的线性组合标签, 实例化两个不同 fragment 宽度的 SM90 调度回调, 检查各自的初始 alpha 和 beta.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_linear_combination.cu](fusion_linear_combination.cu), [sm90_tma_dispatch.cu](sm90_tma_dispatch.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [FusionCallbacksTraits · 提取融合回调对应的操作和 tile](fusion_callbacks_traits.cu)
  - `FusionCallbacksTraits` 提取融合回调对应的操作和 tile
  - 有标签的回调能提取原始运算和 CTA tile. 直接给出的自定义叶节点回退到通用 FusionOperation 元数据.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_operation.cu](fusion_operation.cu), [fusion_callbacks.cu](fusion_callbacks.cu), [acc_fetch.cu](acc_fetch.cu)

- [ ] [FusionOperation::ElementScalar · 读取无标量类型的默认元数据](fusion_operation_element_scalar.cu)
  - `FusionOperation::ElementScalar` 用 void 表示默认融合操作元数据没有声明标量类型.
  - 验证 FusionOperation 的 ElementScalar 为 void. 将 visitor 直接交给 FusionCallbacksTraits 时, 验证回退的操作类型仍暴露这个标记.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_callbacks_traits.cu](fusion_callbacks_traits.cu)

- [ ] [FusionCallbacksTraits::ElementCompute · 读取回调声明的计算类型](fusion_callbacks_element_compute.cu)
  - `FusionCallbacksTraits::ElementCompute` 提取融合操作声明的计算类型
  - 用一个计算类型为 float 的融合操作和一个直接 visitor 检查 trait. 有融合操作标签时返回 float, 直接 visitor 返回 void.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_callbacks_traits.cu](fusion_callbacks_traits.cu), [fusion_linear_combination.cu](fusion_linear_combination.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [PlainAcc · 直接输出累加器](plain_acc.cu)
  - `PlainAcc` 直接输出累加器
  - SM90 的 PlainAcc 参数结构为空. 以静态断言核对没有缩放与 C 输入, 输出类型按标签确定.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_callbacks.cu](fusion_callbacks.cu), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [ScaledAcc · 给累加器乘上输出系数](scaled_acc.cu)
  - `ScaledAcc` 给累加器乘上输出系数
  - 检查 alpha 默认值为 1, 验证可传入外部缩放值, 且该标签关闭了 C 输入.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_callbacks.cu](fusion_callbacks.cu)

- [ ] [FusionOperation::ActivationFn · 读取默认激活类型](fusion_operation_activation_fn.cu)
  - `FusionOperation::ActivationFn` 以 void 表示融合操作未声明逐元素激活类型.
  - 验证默认类型为 void, 并检查只做缩放累加或线性组合的融合标签继承同一个类型.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_operation.cu](fusion_operation.cu), [scaled_acc.cu](scaled_acc.cu), [fusion_linear_combination.cu](fusion_linear_combination.cu)

- [ ] [ScaledAcc::ElementOutput · 取得融合尾处理的输出元素类型](scaled_acc_element_output.cu)
  - `ScaledAcc::ElementOutput` 读取融合操作写入的元素类型
  - 用 half 输出、float 计算和 double 缩放的配置, 检查 ScaledAcc 与派生的融合 LinearCombination 暴露同一类型.
  - CUDA 目标架构 `sm_90a`
  - 先修 [scaled_acc.cu](scaled_acc.cu), [fusion_linear_combination.cu](fusion_linear_combination.cu), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [ScaledAcc::ElementCompute · 取得融合尾处理的计算类型](scaled_acc_element_compute.cu)
  - `ScaledAcc::ElementCompute` 读取融合算术的计算类型
  - 用 half 输出、float 计算和 double 缩放的配置, 检查 ScaledAcc 与派生的融合 LinearCombination 暴露同一类型.
  - CUDA 目标架构 `sm_90a`
  - 先修 [scaled_acc.cu](scaled_acc.cu), [fusion_linear_combination.cu](fusion_linear_combination.cu), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [ScaledAcc::ElementScalar · 取得融合尾处理的缩放系数类型](scaled_acc_element_scalar.cu)
  - `ScaledAcc::ElementScalar` 读取 alpha 和 beta 的标量类型
  - 用 half 输出、float 计算和 double 缩放的配置, 检查 ScaledAcc 与派生的融合 LinearCombination 暴露同一类型.
  - 省略系数类型时, 检查 ElementScalar 默认为计算类型 float.
  - CUDA 目标架构 `sm_90a`
  - 先修 [scaled_acc.cu](scaled_acc.cu), [fusion_linear_combination.cu](fusion_linear_combination.cu), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [LinCombEltAct · 在线性组合后应用激活](lin_comb_elt_act.cu)
  - `LinCombEltAct` 在线性组合后应用激活
  - 从 ReLU 融合标签选出回调. 用 CPU 比较所得激活类型对负输入和正输入的作用.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_callbacks.cu](fusion_callbacks.cu), [relu.cu](relu.cu)

- [ ] [LinCombPerRowBias · 为每个输出行设置独立偏置](lin_comb_per_row_bias.cu)
  - `LinCombPerRowBias` 为每个输出行设置独立偏置
  - M 步长为 1, N 步长为 0. 读同一行的两列得到相同偏置, 换行后读到不同值.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_callbacks.cu](fusion_callbacks.cu), [col_broadcast.cu](col_broadcast.cu)

- [ ] [LinCombPerColBias · 为每个输出列设置独立偏置](lin_comb_per_col_bias.cu)
  - `LinCombPerColBias` 为每个输出列设置独立偏置
  - N 步长为 1, M 步长为 0. 同一列跨行复用偏置, 换列后读到不同值.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_callbacks.cu](fusion_callbacks.cu), [row_broadcast.cu](row_broadcast.cu)

- [ ] [LinCombTopKSoftmaxCol · 将 Top-K Softmax 绑定到线性组合尾处理](lin_comb_topk_softmax_col.cu)
  - `LinCombTopKSoftmaxCol` 将 Top-K Softmax 绑定到线性组合尾处理
  - 实例化 Top-2 与 Top-4 的 SM90 回调, 验证 K 改变回调类型且 alpha、beta 的接口保持一致.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_callbacks.cu](fusion_callbacks.cu)

- [ ] [LinCombBlockScaleFactor · 指定块缩放尾处理的缩放因子格式](lin_comb_block_scale_factor.cu)
  - `LinCombBlockScaleFactor` 指定块缩放尾处理的缩放因子格式
  - 核对每 32 个元素共用一个缩放因子. 缩放因子为 UE8M0, 按行主序存放.
  - CUDA 目标架构 `sm_90a`
  - 先修 [fusion_linear_combination.cu](fusion_linear_combination.cu), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [float_ue8m0_t.cpp](../numeric/float_ue8m0_t.cpp), [row_major.cpp](../layout/row_major.cpp)

- [ ] [LinCombEltActBlockScaleFactor · 为激活输出选择块缩放配置](lin_comb_elt_act_block_scale_factor.cu)
  - `LinCombEltActBlockScaleFactor` 为激活输出选择块缩放配置
  - 同时核对 ReLU 与块缩放两个能力位, 以及每 16 个输出一组的缩放向量宽度.
  - CUDA 目标架构 `sm_90a`
  - 先修 [lin_comb_elt_act.cu](lin_comb_elt_act.cu), [lin_comb_block_scale_factor.cu](lin_comb_block_scale_factor.cu), [float_ue4m3_t.cpp](../numeric/float_ue4m3_t.cpp)

- [ ] [LinCombPerColBiasEltActBlockScaleFactor · 为按列偏置的激活输出配置块缩放](lin_comb_col_bias_block_scale.cu)
  - `LinCombPerColBiasEltActBlockScaleFactor` 为按列偏置的激活输出配置块缩放
  - 验证按列偏置、ReLU 和块缩放能力都生效. 偏置维持 FP32, 输出使用 E2M1.
  - CUDA 目标架构 `sm_90a`
  - 先修 [lin_comb_elt_act_block_scale_factor.cu](lin_comb_elt_act_block_scale_factor.cu), [lin_comb_per_col_bias.cu](lin_comb_per_col_bias.cu)

- [ ] [ScaledLinCombPerRowBiasEltActAmaxAux · 描述带激活前辅助输出和最大绝对值的尾处理](scaled_lin_comb_row_bias_amax_aux.cu)
  - `ScaledLinCombPerRowBiasEltActAmaxAux` 描述带激活前辅助输出和最大绝对值的尾处理
  - 核对辅助结果、最大绝对值和按行偏置的能力位. 主输出、辅助输出和 amax 可以采用不同类型.
  - CUDA 目标架构 `sm_90a`
  - 先修 [lin_comb_elt_act.cu](lin_comb_elt_act.cu), [lin_comb_per_row_bias.cu](lin_comb_per_row_bias.cu), [half_t.cpp](../numeric/half_t.cpp), [bf16.cpp](../numeric/bf16.cpp), [column_major.cpp](../layout/column_major.cpp)

- [ ] [LinCombPerRowBiasEltAct · 为按行偏置的融合线性组合接入激活](lin_comb_per_row_bias_elt_act.cu)
  - `LinCombPerRowBiasEltAct` 描述线性组合加按行偏置后执行激活的融合操作.
  - 选用 ReLU, 验证操作描述同时支持读取 C、按行偏置和逐元素激活.
  - CUDA 目标架构 `sm_90a`
  - 先修 [lin_comb_elt_act.cu](lin_comb_elt_act.cu), [lin_comb_per_row_bias.cu](lin_comb_per_row_bias.cu)

- [ ] [LinCombPerRowBiasEltAct::ActivationFn · 取得按行偏置尾处理的激活函数类型](lin_comb_row_bias_activation_fn.cu)
  - `LinCombPerRowBiasEltAct::ActivationFn` 用尾处理计算类型实例化激活函数模板.
  - 让计算采用 float、输出采用 half, 验证 ReLU 仍以 float 实例化.
  - 换用恒等函数, 验证叠加缩放与 amax 的派生标签保留该激活类型.
  - CUDA 目标架构 `sm_90a`
  - 先修 [lin_comb_per_row_bias_elt_act.cu](lin_comb_per_row_bias_elt_act.cu), [scaled_lin_comb_row_bias_amax_aux.cu](scaled_lin_comb_row_bias_amax_aux.cu), [identity_activation.cu](../numeric/identity_activation.cu)

- [ ] [ScaledLinCombPerRowBiasEltActAmaxAux::ElementAmax · 取得尾处理的最大绝对值类型](scaled_lin_comb_row_bias_element_amax.cu)
  - `ScaledLinCombPerRowBiasEltActAmaxAux::ElementAmax` 读取接收最大绝对值的元素类型.
  - 分别检查 amax 类型随计算类型默认采用 float, 以及显式指定后采用 double.
  - CUDA 目标架构 `sm_90a`
  - 先修 [scaled_lin_comb_row_bias_amax_aux.cu](scaled_lin_comb_row_bias_amax_aux.cu)

- [ ] [get_element_aux_t · 查询融合操作的辅助输出元素类型](get_element_aux.cu)
  - `get_element_aux_t` 查询融合操作的辅助输出元素类型
  - 对普通线性组合返回 void. 带辅助输出的融合标签返回其配置的 BF16 类型.
  - CUDA 目标架构 `sm_90a`
  - 先修 [scaled_lin_comb_row_bias_amax_aux.cu](scaled_lin_comb_row_bias_amax_aux.cu)

- [ ] [ProducerLoadArgs · 传递尾处理加载侧的 tile 上下文](producer_load_args.cu)
  - `ProducerLoadArgs` 传递尾处理加载侧的 tile 上下文
  - 对每个 lane 检查线程编号、K 块索引与批次索引, 生产者工厂可以据此选择分批参数.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [make_coord.cpp](../../cute/tensor/make_coord.cpp), [make_tuple.cpp](../../cute/layout/make_tuple.cpp)

- [ ] [ConsumerStoreArgs · 传递尾处理消费者所见的坐标和 C 分片](consumer_store_args.cu)
  - `ConsumerStoreArgs` 传递尾处理消费者所见的坐标和 C 分片
  - 核对 tile 内坐标与 lane 对应. 通过参数绑定的 tCrC 写寄存器视图, 原分片随之改变.
  - CUDA 目标架构 `sm_90a`
  - 先修 [make_tensor.cpp](../../cute/tensor/make_tensor.cpp), [shape.cpp](../../cute/layout/shape.cpp), [make_coord.cpp](../../cute/tensor/make_coord.cpp), [make_tuple.cpp](../../cute/layout/make_tuple.cpp)

- [ ] [EmptyProducerLoadCallbacks · 为无需额外读取的访客提供空实现](empty_producer_load_callbacks.cu)
  - `EmptyProducerLoadCallbacks` 为无需额外读取的访客提供空实现
  - 调用默认的加载阶段接口, 并检查返回对象使用零个子回调. 实验不发出额外内存事务.
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [EmptyConsumerStoreCallbacks · 为消费者生命周期提供空实现](empty_consumer_store_callbacks.cu)
  - `EmptyConsumerStoreCallbacks` 为消费者生命周期提供空实现
  - 派生一个只携带输出标记的回调对象. 继承的循环钩子可以调用, 标记保持原值.
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [is_C_load_needed · 判断尾处理是否需要源矩阵 C](ev_is_c_load_needed.cu)
  - `is_C_load_needed` 判断尾处理是否需要源矩阵 C
  - 用同一访客的 float 与 void 实例对比, 验证 C 存在时返回真、缺省时返回假.
  - CUDA 目标架构 `sm_90a`
  - 先修 [src_fetch.cu](src_fetch.cu)

- [ ] [is_producer_load_needed · 判断访客是否需要生产者加载阶段](ev_is_producer_load_needed.cu)
  - `is_producer_load_needed` 判断访客是否需要生产者加载阶段
  - 对比仅使用累加器的叶节点和读取 C 的叶节点. 源矩阵缺省时也无需生产者加载.
  - CUDA 目标架构 `sm_90a`
  - 先修 [acc_fetch.cu](acc_fetch.cu), [ev_is_c_load_needed.cu](ev_is_c_load_needed.cu)

- [ ] [get_producer_load_callbacks · 生成针对当前 tile 的加载回调](ev_get_producer_load_callbacks.cu)
  - `get_producer_load_callbacks` 生成针对当前 tile 的加载回调
  - 先构造累加器叶节点的加载参数, 再取回调. 校验它采用无需额外拷贝的空实现.
  - CUDA 目标架构 `sm_90a`
  - 先修 [producer_load_args.cu](producer_load_args.cu), [empty_producer_load_callbacks.cu](empty_producer_load_callbacks.cu), [acc_fetch.cu](acc_fetch.cu)

- [ ] [get_consumer_store_callbacks · 生成绑定当前 C 分片的消费回调](ev_get_consumer_store_callbacks.cu)
  - `get_consumer_store_callbacks` 生成绑定当前 C 分片的消费回调
  - 消费者工厂保存原源分片的引用. 修改该分片后, 回调仍观察到修改后的值.
  - CUDA 目标架构 `sm_90a`
  - 先修 [consumer_store_args.cu](consumer_store_args.cu), [src_fetch.cu](src_fetch.cu), [empty_consumer_store_callbacks.cu](empty_consumer_store_callbacks.cu)

- [ ] [visit · 把累加器片段和 C 片段交给消费回调](ev_visit.cu)
  - `visit` 把累加器片段和 C 片段交给消费回调
  - 同一份累加器片段分别送入两个叶节点. 累加器叶返回原值, C 叶返回由 consumer 参数绑定的 C 片段.
  - CUDA 目标架构 `sm_90a`
  - 先修 [ev_get_consumer_store_callbacks.cu](ev_get_consumer_store_callbacks.cu), [acc_fetch.cu](acc_fetch.cu), [array.cpp](../numeric/array.cpp)

- [ ] [begin_sync_needed · 合并消费回调的开始同步需求](ev_begin_sync_needed.cu)
  - `begin_sync_needed` 合并消费回调的开始同步需求
  - 两个子回调都无需同步时整体返回假. 任一个请求开始后同步时, 组合回调返回真.
  - CUDA 目标架构 `sm_90a`
  - 先修 [empty_consumer_store_callbacks.cu](empty_consumer_store_callbacks.cu), [make_tuple.cpp](../../cute/layout/make_tuple.cpp)

- [ ] [Sm90LinearCombination · 用访客树计算 alpha × acc + beta × C](sm90_linear_combination.cu)
  - `Sm90LinearCombination` 用访客树计算 alpha × acc + beta × C
  - 累加器两项为 4 和 10, C 片段按 lane 变化. 令 alpha=0.5、beta=3, 核对两个输出.
  - CUDA 目标架构 `sm_90a`
  - 先修 [ev_visit.cu](ev_visit.cu), [sm90_evt.cu](sm90_evt.cu), [scalar_broadcast.cu](scalar_broadcast.cu), [underlying.cu](underlying.cu)

- [ ] [Sm90ScalarBroadcastPtrArray · 通过指针数组为各组读取标量](scalar_broadcast_ptr_array.cu)
  - `Sm90ScalarBroadcastPtrArray` 通过指针数组为各组读取标量
  - 批次 0 和 1 对应不同的标量指针, 每个线程的消费回调把对应标量广播到整个寄存器片段.
  - CUDA 目标架构 `sm_90a`
  - 先修 [ev_visit.cu](ev_visit.cu), [scalar_broadcast.cu](scalar_broadcast.cu)

- [ ] [sm90_partition_for_epilogue · 按尾处理子块和线程划分输出张量](sm90_partition_for_epilogue.cu)
  - `sm90_partition_for_epilogue` 按尾处理子块和线程划分输出张量
  - 把 8×8 张量拆成两个 8×4 尾处理子块. 每个 lane 在第二子块的元素比第一个大 32. 同时核对源分片与目的分片.
  - CUDA 目标架构 `sm_90a`
  - 先修 [make_tiled_copy.cpp](../../cute/atom/make_tiled_copy.cpp), [universal_copy.cpp](../../cute/atom/universal_copy.cpp), [partition_s.cpp](../../cute/atom/partition_s.cpp), [partition_d.cpp](../../cute/atom/partition_d.cpp), [make_tensor.cpp](../../cute/tensor/make_tensor.cpp)

- [ ] [Sm90AuxStore · 在返回片段的同时写一份辅助输出](sm90_aux_store.cu)
  - `Sm90AuxStore` 在返回片段的同时写一份辅助输出
  - 零 stage 的辅助存储节点直接走寄存器到全局内存. 每个 lane 的原输入继续向下传递, 同时写入独立的全局辅助数组.
  - CUDA 目标架构 `sm_90a`
  - 先修 [ev_visit.cu](ev_visit.cu), [sm90_partition_for_epilogue.cu](sm90_partition_for_epilogue.cu), [round_style.cu](round_style.cu), [stride_type.cpp](../../cute/layout/stride_type.cpp)

- [ ] [Sm90AuxArrayStore · 为指针数组的辅助输出选择存储节点](sm90_aux_array_store.cu)
  - `Sm90AuxArrayStore` 为指针数组的辅助输出选择存储节点
  - 普通批处理给一个共同步长, 分组模式为每组提供独立步长. 核对两种类型的指针数组与步长参数.
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm90_aux_store.cu](sm90_aux_store.cu), [make_layout.cpp](../../cute/layout/make_layout.cpp), [universal_copy.cpp](../../cute/atom/universal_copy.cpp)

- [ ] [TmaWarpSpecialized1Sm · SM100 单 SM 的 TMA 尾处理](tma_warp_specialized_1sm.cu)
  - `TmaWarpSpecialized1Sm` SM100 单 SM 的 TMA 尾处理
  - 该尾处理标签可默认构造，类型本身不存放运行时状态。由构建器使用该类型选中对应的 SM 数量和存储方式。
  - CUDA 目标架构 `sm_100a`
  - 先修 无

- [ ] [TmaWarpSpecialized2Sm · SM100 双 SM 的 TMA 尾处理](tma_warp_specialized_2sm.cu)
  - `TmaWarpSpecialized2Sm` SM100 双 SM 的 TMA 尾处理
  - 该尾处理标签可默认构造，类型本身不存放运行时状态。由构建器使用该类型选中对应的 SM 数量和存储方式。
  - CUDA 目标架构 `sm_100a`
  - 先修 无

- [ ] [NoSmemWarpSpecialized1Sm · SM100 单 SM 的无共享内存尾处理](no_smem_warp_specialized_1sm.cu)
  - `NoSmemWarpSpecialized1Sm` SM100 单 SM 的无共享内存尾处理
  - 该尾处理标签可默认构造，类型本身不存放运行时状态。由构建器使用该类型选中对应的 SM 数量和存储方式。
  - CUDA 目标架构 `sm_100a`
  - 先修 无

- [ ] [NoSmemWarpSpecialized2Sm · SM100 双 SM 的无共享内存尾处理](no_smem_warp_specialized_2sm.cu)
  - `NoSmemWarpSpecialized2Sm` SM100 双 SM 的无共享内存尾处理
  - 该尾处理标签可默认构造，类型本身不存放运行时状态。由构建器使用该类型选中对应的 SM 数量和存储方式。
  - CUDA 目标架构 `sm_100a`
  - 先修 无

- [ ] [PtrArrayTmaWarpSpecialized1Sm · 单 SM 指针数组 TMA 尾处理](ptr_array_tma_warp_specialized_1sm.cu)
  - `PtrArrayTmaWarpSpecialized1Sm` 单 SM 指针数组 TMA 尾处理
  - 用两个编译断言验证它是基础调度的一个独立变体。
  - CUDA 目标架构 `sm_100a`
  - 先修 [tma_warp_specialized_1sm.cu](tma_warp_specialized_1sm.cu)

- [ ] [PtrArrayTmaWarpSpecialized2Sm · 双 SM 指针数组 TMA 尾处理](ptr_array_tma_warp_specialized_2sm.cu)
  - `PtrArrayTmaWarpSpecialized2Sm` 双 SM 指针数组 TMA 尾处理
  - 用两个编译断言验证它是基础调度的一个独立变体。
  - CUDA 目标架构 `sm_100a`
  - 先修 [tma_warp_specialized_2sm.cu](tma_warp_specialized_2sm.cu)

- [ ] [PtrArrayNoSmemWarpSpecialized1Sm · 单 SM 指针数组无共享内存尾处理](ptr_array_no_smem_warp_specialized_1sm.cu)
  - `PtrArrayNoSmemWarpSpecialized1Sm` 单 SM 指针数组无共享内存尾处理
  - 用两个编译断言验证它是基础调度的一个独立变体。
  - CUDA 目标架构 `sm_100a`
  - 先修 [no_smem_warp_specialized_1sm.cu](no_smem_warp_specialized_1sm.cu)

- [ ] [PtrArrayNoSmemWarpSpecialized2Sm · 双 SM 指针数组无共享内存尾处理](ptr_array_no_smem_warp_specialized_2sm.cu)
  - `PtrArrayNoSmemWarpSpecialized2Sm` 双 SM 指针数组无共享内存尾处理
  - 用两个编译断言验证它是基础调度的一个独立变体。
  - CUDA 目标架构 `sm_100a`
  - 先修 [no_smem_warp_specialized_2sm.cu](no_smem_warp_specialized_2sm.cu)

- [ ] [FastF32NoSmemWarpSpecialized2Sm · 双 SM 的快速 FP32 尾处理](fast_f32no_smem_warp_specialized_2sm.cu)
  - `FastF32NoSmemWarpSpecialized2Sm` 双 SM 的快速 FP32 尾处理
  - 用两个编译断言验证它是基础调度的一个独立变体。
  - CUDA 目标架构 `sm_100a`
  - 先修 [no_smem_warp_specialized_2sm.cu](no_smem_warp_specialized_2sm.cu)

- [ ] [Sm90PtrArrayTmaWarpSpecialized · Hopper 指针数组尾处理流水线](sm90_ptr_array_tma_dispatch.cu)
  - `Sm90PtrArrayTmaWarpSpecialized` Hopper 指针数组尾处理流水线
  - 分别检查读 C 与写 D 的缓冲级数、每个片段的元素个数和共享内存复用选项。指针数组策略还记录参与尾处理的 warp group 数。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [Sm100TmaWarpSpecialized · SM100 尾处理的流水线静态参数](sm100_tma_dispatch.cu)
  - `Sm100TmaWarpSpecialized` SM100 尾处理的流水线静态参数
  - 分别检查读 C 与写 D 的缓冲级数、每个片段的元素个数和共享内存复用选项。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [Sm120PtrArrayTmaWarpSpecialized · SM120 指针数组尾处理流水线](sm120_ptr_array_tma_dispatch.cu)
  - `Sm120PtrArrayTmaWarpSpecialized` SM120 指针数组尾处理流水线
  - 分别检查读 C 与写 D 的缓冲级数、每个片段的元素个数和共享内存复用选项。指针数组策略还记录参与尾处理的 warp group 数。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [dGELU · 由前向输入计算 GELU 梯度](dgelu.cu)
  - `dGELU` 将上游梯度乘以 tanh 近似 GELU 对原输入的导数。
  - 对正负输入用中心差分独立核对梯度，输入为零时导数等于 0.5。核对四元素片段与标量结果一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gelu_taylor.cu](gelu_taylor.cu), [array.cpp](../numeric/array.cpp)

- [ ] [dReLU · 按前向掩码选择上游梯度](drelu.cu)
  - `dReLU` 前向 ReLU 通过的位置保留梯度，其余置零。
  - 核对标量和四元素片段的布尔掩码，保留负的上游梯度，并清零未通过的梯度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [relu.cu](relu.cu), [array.cpp](../numeric/array.cpp)

- [ ] [Tanh · 计算双曲正切激活](tanh.cu)
  - `Tanh` 对标量或片段逐元素施加 tanh。
  - 核对正、负、零和较大输入的数值，以及四元素片段的逐元素结果。
  - CUDA 目标架构 `sm_90a`
  - 先修 [fast_tanh.cu](../numeric/fast_tanh.cu), [array.cpp](../numeric/array.cpp)
