# 元素与数组

先看单个元素的宽度, 再看数组, 对齐和数值转换.

- [ ] [half_t - 半精度数值](half_t.cu)
  - `half_t` 表示一个半精度浮点数
  - 一个 half_t 占 2 字节. 1.5 可以精确往返转换.
  - 先修 无

- [ ] [Array - 固定长度数组](array.cu)
  - `Array` 固定长度的同类型元素容器
  - 下标范围从 0 到 3. 最后一个元素的值为 9.
  - 先修 无

- [ ] [AlignedArray - 对齐由类型保证](aligned_array.cu)
  - `AlignedArray` 固定元素数和对齐要求, 可作为一次向量访问的类型
  - 连续 4 个 float 共 16 字节, 本例类型的对齐要求也为 16 字节.
  - warp 内每个线程使用独立的 16 字节对齐共享数组, 并读取相邻线程写入的值.
  - 先修 [array.cu](array.cu)

- [ ] [NumericArrayConverter - 批量转换元素类型](numeric_array_converter.cu)
  - `NumericArrayConverter` 将固定数量的源元素转换为指定目标类型
  - 4 个 float 转换成 4 个 half_t, 这些四分之一的倍数可精确表示.
  - 先修 [array.cu](array.cu), [half_t.cu](half_t.cu)

- [ ] [sizeof_bits - 按位计算访问宽度](sizeof_bits.cpp)
  - `sizeof_bits` 取得元素类型的位数. 除以 8 才是整字节类型的字节数.
  - 一次 128 位访问可以承载 8 个 half 或 4 个 float.
  - 先修 [half_t.cu](half_t.cu)

- [ ] [bfloat16_t - 浮点元素的存储宽度](bf16.cu)
  - `bfloat16_t` 保留 8 位指数的 16 位浮点类型.
  - 数值 1.5 可以精确表示. 分别验证字节数和转换后的值.
  - 先修 无

- [ ] [float_e5m2_t - 浮点元素的存储宽度](fp8_e5m2.cu)
  - `float_e5m2_t` 使用 5 位指数和 2 位尾数的八位浮点类型.
  - 数值 1.5 可以精确表示. 分别验证字节数和转换后的值.
  - 先修 无

- [ ] [int4b_t - 用 4 位表示量化权重](int4.cu)
  - `int4b_t` 用 CUTLASS 的亚字节标量表示量化值. Array 按逻辑位宽紧凑存储多个值.
  - 核对逻辑位宽和 8 个值的打包字节数. 改写中间位置后, 核对相邻量化值保持.
  - 先修 [array.cu](array.cu), [sizeof_bits.cpp](sizeof_bits.cpp)

- [ ] [cute::sizeof_bits_v - 按逻辑位宽计算打包字节数](sizeof_bits_v.cpp)
  - `cute::sizeof_bits_v` 查询 CUTLASS 元素类型的逻辑位宽, 可用于计算打包数据或事务的字节数.
  - 16 个 int4 元素打包后占 8 字节. 16 个 half 元素占 32 字节.
  - 先修 [int4.cu](int4.cu), [half_t.cu](half_t.cu)

- [ ] [float_e2m1_t - 表示有符号的四位浮点输入](float_e2m1_t.cu)
  - `float_e2m1_t` 一个符号位, 两个指数位和一个尾数位, 可以表示最多 6 的有限数.
  - 检查可精确表示的半步值, 以及正负输入超出范围时的饱和结果.
  - 先修 [sizeof_bits.cpp](sizeof_bits.cpp)

- [ ] [float_ue8m0_t - 用八位指数表示正的缩放因子](float_ue8m0_t.cu)
  - `float_ue8m0_t` UE8M0 没有符号位和尾数位, 精确表示二的幂, 适用于块缩放因子.
  - 检查 1/2, 1 和 8 的往返转换及逻辑存储位宽.
  - 先修 [sizeof_bits.cpp](sizeof_bits.cpp)

- [ ] [cutlass::fast_tanh - 计算设备端近似双曲正切](fast_tanh.cu)
  - `cutlass::fast_tanh` Hopper 上的 float 版本使用近似指令, 结果可用容差与主机双曲正切比较.
  - 一个 warp 同时计算 -0.5, 0 和 0.5, 验证容差, 奇对称与零点.
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [cutlass::epilogue::thread::Identity - 在尾处理传递数值而不应用激活](identity_activation.cu)
  - `cutlass::epilogue::thread::Identity` 在尾处理传递数值而不应用激活
  - 比较两个元素的输出和输入, 包括负值. 尾处理可以用同一套激活模板选择恒等操作.
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cu](array.cu)

- [ ] [cutlass::gcd - 计算两个分块尺寸的最大公约数](gcd.cu)
  - `cutlass::gcd` 计算两个分块尺寸的最大公约数
  - 64 和 48 的公约数是 16, 互质尺寸返回 1.
  - 先修 无

- [ ] [cutlass::clz - 计算整数二进制的前导零](clz.cu)
  - `cutlass::clz` 计算整数二进制的前导零
  - 32 位无符号整数 8 有 28 个前导零.
  - 先修 无

- [ ] [cutlass::swap - 交换两个标量值](swap.cu)
  - `cutlass::swap` 交换两个标量值
  - 两个值经交换后各自等于对方的初值.
  - 先修 无

- [ ] [cutlass::ceil_div - 向上取整计算 tile 数量](ceil_div.cu)
  - `cutlass::ceil_div` 向上取整计算 tile 数量
  - 13 个元素每块 4 个需要 4 块, 16 个元素也需要 4 块.
  - 先修 无

- [ ] [cutlass::round_up - 将数量向上对齐到倍数](round_up.cu)
  - `cutlass::round_up` 将数量向上对齐到倍数
  - 13 向上对齐到 4 的倍数为 16, 16 保持不变.
  - 先修 无
