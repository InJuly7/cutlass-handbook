# 元素与数组

先看单个元素的宽度, 再看数组、对齐和数值转换.

- [ ] [half_t · 半精度数值](half_t.cpp)
  - `half_t` 表示一个半精度浮点数
  - 一个 half_t 占 2 字节. 1.5 可以精确往返转换.
  - 先修 无

- [ ] [Array · 固定长度数组](array.cpp)
  - `Array` 固定长度的同类型元素容器
  - 下标范围从 0 到 3. 最后一个元素的值为 9.
  - 先修 无

- [ ] [cutlass::make_Array · 从元素推导固定长度数组](make_array.cpp)
  - `cutlass::make_Array` 从同类型实参推导 Array 的元素类型与长度, 按实参顺序保存元素.
  - 核对单元素和四元素重载的返回类型. 四个元素的下标顺序与传入顺序一致.
  - 先修 [array.cpp](array.cpp)

- [ ] [AlignedArray · 对齐由类型保证](aligned_array.cpp)
  - `AlignedArray` 固定元素数和对齐要求, 可作为一次向量访问的类型
  - 连续 4 个 float 共 16 字节, 本例类型的对齐要求也为 16 字节.
  - 先修 [array.cpp](array.cpp)

- [ ] [NumericArrayConverter · 批量转换元素类型](numeric_array_converter.cu)
  - `NumericArrayConverter` 将固定数量的源元素转换为指定目标类型
  - 4 个 float 转换成 4 个 half_t, 这些四分之一的倍数可精确表示.
  - 先修 [array.cpp](array.cpp), [half_t.cpp](half_t.cpp)

- [ ] [sizeof_bits · 按位计算访问宽度](sizeof_bits.cpp)
  - `sizeof_bits` 取得元素类型的位数. 除以 8 才是整字节类型的字节数.
  - 一次 128 位访问可以承载 8 个 half 或 4 个 float.
  - 先修 [half_t.cpp](half_t.cpp)

- [ ] [bfloat16_t · 浮点元素的存储宽度](bf16.cpp)
  - `bfloat16_t` 保留 8 位指数的 16 位浮点类型。
  - 数值 1.5 可以精确表示. 分别验证字节数和转换后的值.
  - 先修 无

- [ ] [float_e5m2_t · 浮点元素的存储宽度](fp8_e5m2.cpp)
  - `float_e5m2_t` 使用 5 位指数和 2 位尾数的八位浮点类型。
  - 数值 1.5 可以精确表示. 分别验证字节数和转换后的值.
  - 先修 无

- [ ] [int4b_t · 用 4 位表示量化权重](int4.cpp)
  - `int4b_t` 用 CUTLASS 的亚字节标量表示量化值. Array 按逻辑位宽紧凑存储多个值.
  - 核对逻辑位宽和 8 个值的打包字节数. 改写中间位置后, 核对相邻量化值保持.
  - 先修 [array.cpp](array.cpp), [sizeof_bits.cpp](sizeof_bits.cpp)

- [ ] [uint4b_t · 用 4 位表示量化权重](uint4.cpp)
  - `uint4b_t` 用 CUTLASS 的亚字节标量表示量化值. Array 按逻辑位宽紧凑存储多个值.
  - 核对逻辑位宽和 8 个值的打包字节数. 改写中间位置后, 核对相邻量化值保持.
  - 先修 [array.cpp](array.cpp), [sizeof_bits.cpp](sizeof_bits.cpp)

- [ ] [cutlass::fast_max · 取较大值](fast_max.cpp)
  - `cutlass::fast_max` 通用模板比较两个同类型元素. float 特化调用 fmaxf.
  - 验证整数和浮点上界. float 的一个输入为 NaN 时返回另一个数.
  - 先修 无

- [ ] [cutlass::fast_exp · 计算浮点指数](fast_exp.cpp)
  - `cutlass::fast_exp` 使用 CUTLASS 提供的浮点指数接口计算 e 的输入次方。
  - 以正值、零和负值核对浮点结果，并检查同一轮 softmax 的减最大值之后仍得到相同的概率。
  - 先修 无

- [ ] [cutlass::fast_sqrt · 取非负数的平方根](fast_sqrt.cpp)
  - `cutlass::fast_sqrt` 以相同接口在主机和设备计算浮点平方根. float 和 double 保留各自的返回类型.
  - 核对 float、double 两种重载的返回类型及零和完全平方数的结果.
  - 先修 无

- [ ] [cute::sizeof_bits_v · 按逻辑位宽计算打包字节数](sizeof_bits_v.cpp)
  - `cute::sizeof_bits_v` 查询 CUTLASS 元素类型的逻辑位宽, 可用于计算打包数据或事务的字节数.
  - 16 个 int4 元素打包后占 8 字节. 16 个 half 元素占 32 字节.
  - 先修 [int4.cpp](int4.cpp), [half_t.cpp](half_t.cpp)

- [ ] [float_e2m1_t · 表示有符号的四位浮点输入](float_e2m1_t.cpp)
  - `float_e2m1_t` 一个符号位、两个指数位和一个尾数位, 可以表示最多 6 的有限数.
  - 检查可精确表示的半步值, 以及正负输入超出范围时的饱和结果.
  - 先修 [sizeof_bits.cpp](sizeof_bits.cpp)

- [ ] [float_ue8m0_t · 用八位指数表示正的缩放因子](float_ue8m0_t.cpp)
  - `float_ue8m0_t` UE8M0 没有符号位和尾数位, 精确表示二的幂, 适用于块缩放因子.
  - 检查 1/2、1 和 8 的往返转换及逻辑存储位宽.
  - 先修 [sizeof_bits.cpp](sizeof_bits.cpp)

- [ ] [cutlass::platform::bit_cast · 按同位宽类型解释存储位](platform_bit_cast.cu)
  - `cutlass::platform::bit_cast` 以目标类型解释同等宽度的输入位. 此处展示 CUDA 设备端使用方式.
  - 在设备上取得 1.0f 的 IEEE 754 位模式，再按 float 解释后得到 1.0f.
  - 先修 无

- [ ] [cutlass::half_t::bitcast · 按原始位构造半精度数](half_bitcast.cpp)
  - `cutlass::half_t::bitcast` 直接解释 16 位 IEEE binary16 编码，无需先构造 float 数值。
  - 编码 0x3e00 表示 1.5，0xc000 表示 -2。
  - 先修 [half_t.cpp](half_t.cpp)

- [ ] [cutlass::constants::negative_zero · 构造保留符号位的零](negative_zero.cpp)
  - `cutlass::constants::negative_zero` 为所选 CUTLASS 元素类型构造负零，可用作区分正负零的标记值。
  - FP32 与 FP16 的负零均与 0 数值相等；转成 FP32 后符号检查均为负。
  - 先修 [half_t.cpp](half_t.cpp)

- [ ] [cutlass::fast_tanh · 计算设备端近似双曲正切](fast_tanh.cu)
  - `cutlass::fast_tanh` Hopper 上的 float 版本使用近似指令，结果可用容差与主机双曲正切比较。
  - 一个 warp 同时计算 -0.5、0 和 0.5，验证容差、奇对称与零点。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [float_e3m2_t · 表示低位浮点值](float_e3m2_t.cpp)
  - `float_e3m2_t` E3M2 用三位指数和两位显式尾数表示 FP6 元素。
  - 用逻辑位宽检查 6 位编码，同时验证 1.75 在该格式中可精确往返。
  - 先修 [sizeof_bits_v.cpp](sizeof_bits_v.cpp)

- [ ] [float_ue4m3_t · 表示低位浮点值](float_ue4m3_t.cpp)
  - `float_ue4m3_t` 无符号 E4M3 浮点类型用于 NVFP4 的细粒度缩放因子。
  - 用逻辑位宽检查 8 位编码，同时验证 1.5 在该格式中可精确往返。
  - 先修 [sizeof_bits_v.cpp](sizeof_bits_v.cpp)

- [ ] [mx_float6_t · 绑定数据类型与缩放类型](mx_float6_t.cpp)
  - `mx_float6_t` 为主循环构建器同时提供 MXFP6 的数据元素类型与缩放因子类型。
  - 核对 DataType 为 float_e3m2_t，ScaleFactorType 为 float_ue8m0_t。
  - 先修 [float_e3m2_t.cpp](float_e3m2_t.cpp), [float_ue8m0_t.cpp](float_ue8m0_t.cpp)

- [ ] [mx_float4_t · 绑定数据类型与缩放类型](mx_float4_t.cpp)
  - `mx_float4_t` 为主循环构建器同时提供 MXFP4 的数据元素类型与缩放因子类型。
  - 核对 DataType 为 float_e2m1_t，ScaleFactorType 为 float_ue8m0_t。
  - 先修 [float_e2m1_t.cpp](float_e2m1_t.cpp), [float_ue8m0_t.cpp](float_ue8m0_t.cpp)

- [ ] [nv_float4_t · 绑定数据类型与缩放类型](nv_float4_t.cpp)
  - `nv_float4_t` 为主循环构建器同时提供 NVFP4 的数据元素类型与缩放因子类型。
  - 核对 DataType 为 float_e2m1_t，ScaleFactorType 为 float_ue4m3_t。
  - 先修 [float_e2m1_t.cpp](float_e2m1_t.cpp), [float_ue4m3_t.cpp](float_ue4m3_t.cpp)

- [ ] [AlignedBuffer · 保留静态容量和起始地址对齐](aligned_buffer.cu)
  - `AlignedBuffer` 以指定字节对齐保存固定数量的元素，按逻辑元素位宽计算所占存储。
  - 核对默认和显式对齐，并验证 5 个 4 位元素需要 3 字节的逻辑存储。
  - CUDA 目标架构 `sm_90a`
  - 先修 [uint4.cpp](uint4.cpp)

- [ ] [cutlass::bits_to_bytes · 将位数向上取整为字节数](bits_to_bytes.cpp)
  - `cutlass::bits_to_bytes` 按 8 位为一个字节换算所需存储, 不足整字节时向上取整.
  - 比较 0、8 和 9 位的结果, 再核对 17 个四位元素需要 9 字节.
  - 先修 无

- [ ] [cutlass::tfloat32_t · 存放舍入到 TF32 精度的数值](tfloat32_t.cpp)
  - `cutlass::tfloat32_t` 使用 32 位存储和 FP32 指数范围表达 10 位尾数的 TensorFloat-32.
  - 用两个靠近 1 的 FP32 值验证舍入到 1.0 和相邻的 TF32 值.
  - 先修 无

- [ ] [float_e2m3_t · 检查低精度浮点格式的位宽和可表示值](float_e2m3.cpp)
  - `float_e2m3_t` 检查低精度浮点格式的位宽和可表示值
  - 类型的逻辑位宽为 6。用两个可精确表示的数验证 float 构造与转换。
  - 先修 [sizeof_bits.cpp](sizeof_bits.cpp)

- [ ] [float_ue5m3_t · 检查低精度浮点格式的位宽和可表示值](float_ue5m3.cpp)
  - `float_ue5m3_t` 检查低精度浮点格式的位宽和可表示值
  - 类型的逻辑位宽为 8。用两个可精确表示的数验证 float 构造与转换。
  - 先修 [sizeof_bits.cpp](sizeof_bits.cpp)

- [ ] [uint1b_t · 用一个逻辑位存储 0 或 1](uint1.cpp)
  - `uint1b_t` 用一个逻辑位存储 0 或 1
  - 由八个 1 位元素组成的 CUTLASS 数组占一个字节。依次写入交替模式并逐元素读回。
  - 先修 [array.cpp](array.cpp)

- [ ] [cutlass::is_subbyte · 按逻辑位宽区分小于字节的元素](cutlass_is_subbyte.cpp)
  - `cutlass::is_subbyte` 按逻辑位宽区分小于字节的元素
  - FP6 和 1 位掩码包括 const 修饰时仍为亚字节类型，FP8 和普通整数字节不满足该判定。
  - 先修 [float_e2m3.cpp](float_e2m3.cpp), [fp8_e5m2.cpp](fp8_e5m2.cpp), [uint1.cpp](uint1.cpp)

- [ ] [cutlass::complex · 表示实部和虚部并执行复数乘法](complex_number.cpp)
  - `cutlass::complex` 表示实部和虚部并执行复数乘法
  - 检查 (2+3i)×(4−i) 的实部 11 和虚部 10。
  - 先修 无

- [ ] [RealType · 读取标量或复数的实分量类型](real_type.cpp)
  - `RealType` 普通浮点数得到自身类型。CUTLASS 复数得到其分量类型。
  - 用编译期断言核对 float、complex<float> 和 complex<double>。
  - 先修 [complex_number.cpp](complex_number.cpp)

- [ ] [cutlass::is_complex · 在编译期识别 CUTLASS 复数](cutlass_is_complex.cpp)
  - `cutlass::is_complex` 在编译期识别 CUTLASS 复数
  - 一个复数类型和一个实标量分别走不同的编译期分支。
  - 先修 [complex_number.cpp](complex_number.cpp)

- [ ] [Quaternion · 验证四元数的分量顺序和非交换乘法](quaternion.cpp)
  - `Quaternion` 验证四元数的分量顺序和非交换乘法
  - 构造纯虚基 i 与 j。验证 i×j 产生 +k，交换顺序得到 −k。
  - 先修 无

- [ ] [NumericConverterClamp · 转换前将数值限制到目标类型的值域](numeric_converter_clamp.cu)
  - `NumericConverterClamp` 转换前将数值限制到目标类型的值域
  - 将 int32 转为 int8，验证 −200 与 200 分别饱和到 −128 与 127，范围内的值保持一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [cutlass::absolute_value_op · 逐元素计算标量和数组绝对值](absolute_value_op.cpp)
  - `cutlass::absolute_value_op` 逐元素计算标量和数组绝对值
  - 验证标量 −3 和长度 3 数组中的负数取绝对值，零与正数保持一致。
  - 先修 [array.cpp](array.cpp)

- [ ] [cutlass::maximum · 逐对选择两个数组各位置的较大值](maximum.cpp)
  - `cutlass::maximum` 逐对选择两个数组各位置的较大值
  - 比较 (−2,4) 和 (3,−7)，验证较大值逐元素得到 (3,4)。
  - 先修 [array.cpp](array.cpp)

- [ ] [cutlass::minimum · 逐对选择两个数组各位置的较小值](minimum.cpp)
  - `cutlass::minimum` 逐对选择两个数组各位置的较小值
  - 比较 (−2,4) 和 (3,−7)，验证较小值逐元素得到 (-2,-7)。
  - 先修 [array.cpp](array.cpp)

- [ ] [maximum_with_nan_propogation · 在最大值比较中保留 NaN](maximum_nan_propagation.cpp)
  - `maximum_with_nan_propogation` 在最大值比较中保留 NaN
  - 验证单侧 NaN 都会传递到结果。旧拼法是 maximum_with_nan_propagation 的兼容别名。
  - 先修 无

- [ ] [maximum_absolute_value_reduction · 将绝对值最大值归约到已有标量](maximum_absolute_value_reduction.cpp)
  - `maximum_absolute_value_reduction` 将绝对值最大值归约到已有标量
  - 用已有标量初始化归约，负值 −7 取绝对值得到 7。更大的初始值 11 保留。
  - 先修 [array.cpp](array.cpp)

- [ ] [cutlass::multiply_add · 为每个片段元素执行乘加累积](multiply_add_functor.cpp)
  - `cutlass::multiply_add` 为每个片段元素执行乘加累积
  - 逐个核对 a×b+c，数组分量互不影响。这里使用可精确表示的输入和输出。
  - 先修 [array.cpp](array.cpp)

- [ ] [cutlass::reciprocal_approximate · 在 GPU 上逐元素估算倒数](reciprocal_approximate.cu)
  - `cutlass::reciprocal_approximate` 在 GPU 上逐元素估算倒数
  - 用一个 warp 比较两个浮点元素的近似倒数和除法参考值。对负元素同时检查符号。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](array.cpp)

- [ ] [cutlass::reciprocal_approximate_ftz · 在倒数计算中将非正规输入置零](reciprocal_approximate_ftz.cu)
  - `cutlass::reciprocal_approximate_ftz` 在倒数计算中将非正规输入置零
  - 一个 warp 校验最小正非正规 FP32 输入返回正无穷，并对同一数组的普通输入核对 1/4。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](array.cpp)

- [ ] [cutlass::fast_exp_op · 逐槽计算片段中的指数函数](fast_exp_op.cu)
  - `cutlass::fast_exp_op` 逐槽计算片段中的指数函数
  - 一个 warp 核对长度为 3 的 FP16 片段。前两项进入两个半精度元素的路径，第三项验证奇数尾部。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](array.cpp), [half_t.cpp](half_t.cpp)

- [ ] [cutlass::epilogue::thread::Identity · 在尾处理传递数值而不应用激活](identity_activation.cu)
  - `cutlass::epilogue::thread::Identity` 在尾处理传递数值而不应用激活
  - 比较两个元素的输出和输入，包括负值。尾处理可以用同一套激活模板选择恒等操作。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](array.cpp)

- [ ] [cutlass::index_sequence · 用类型携带编译期下标包](index_sequence.cpp)
  - `cutlass::index_sequence` 用类型携带编译期下标包
  - 在不需要运行期数组的情况下区分不同的下标包，并检查相同下标产生同一类型。
  - 先修 无

- [ ] [cutlass::make_index_sequence · 生成从零到上界之前的编译期下标](make_index_sequence.cpp)
  - `cutlass::make_index_sequence` 生成从零到上界之前的编译期下标
  - 对 N=4 验证类型包含 0、1、2、3，供模板参数包展开使用。
  - 先修 [index_sequence.cpp](index_sequence.cpp)

- [ ] [cutlass::platform::numeric_limits · 读取 CUTLASS 浮点类型的数值界限](cutlass_numeric_limits.cpp)
  - `cutlass::platform::numeric_limits` 读取 CUTLASS 浮点类型的数值界限
  - 读取 BF16 的最大有限值和正无穷。用 float 表示这两个值并检查它们的分类。
  - 先修 [bf16.cpp](bf16.cpp), [max.cpp](../../cute/layout/max.cpp)
