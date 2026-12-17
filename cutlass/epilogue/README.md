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
  - 先修 无

- [ ] [LinearCombinationRelu · 在线性组合后应用阈值](linear_relu.cu)
  - `LinearCombinationRelu` 将 alpha×累加值和 beta×源值相加, 对结果应用 ReLu.
  - 两元素的线性组合分别是 -2 和 8. 阈值为 0, 最终得到 0 和 8.
  - 先修 [relu.cu](relu.cu), [array.cpp](../numeric/array.cpp)

- [ ] [SiLu · 对输入乘上其 sigmoid](silu.cu)
  - `SiLu` 以 x×sigmoid(x) 计算平滑激活.
  - 输入 0 得到 0, 输入 1 的结果等于 sigmoid(1).
  - 先修 [sigmoid.cu](sigmoid.cu)

- [ ] [NumericConverter · 转换一个元素并选择舍入方式](numeric_converter.cu)
  - `NumericConverter` 以目标类型、源类型、舍入模式实例化单元素转换.
  - 同一个非整数 1.75 朝零得到 1, 舍入到最近整数得到 2.
  - 先修 [round_style.cu](round_style.cu)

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
