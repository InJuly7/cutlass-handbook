# CuTe 转发与调试工具

验证 host 和 device 通用的参数转发, 以及设备端日志的线程筛选.

- [ ] [thread0 - 只让整个网格的首线程执行](thread0.cu)
  - `thread0` 在设备端只选中第一个 block 的第一个线程.
  - 两个 block 各启动一个 warp, 只允许索引 0 的线程写 1.
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [cute::for_each - 将同一操作应用到元组的各轴](for_each.cu)
  - `cute::for_each` 遍历元组的顶层元素, 并按顺序调用传入的函数.
  - 分别核对每次调用收到的值和调用次数.
  - 先修 [make_tuple.cu](../layout/make_tuple.cu)

- [ ] [cute::int_sequence - 用类型携带编译期 int 序列](int_sequence.cpp)
  - `cute::int_sequence` 将 int 值包编码为类型, 序列本身不需要运行期数组.
  - 0,1,2 对应同一个序列类型; 2,1,0 为不同类型.
  - 先修 [index_sequence.cpp](../layout/index_sequence.cpp)

- [ ] [make_int_sequence - 核对长度 3 的 int 序列从 0 开始, 长度 0 产生空序列](make_int_sequence.cpp)
  - `make_int_sequence` 从编译期长度 N 生成 int 序列 0,1,...,N-1.
  - 核对长度 3 的 int 序列从 0 开始, 长度 0 产生空序列.
  - 先修 [int_sequence.cpp](int_sequence.cpp)

- [ ] [bool_constant - 把布尔值保留在类型中](bool_constant.cpp)
  - `bool_constant` 把布尔值保留在类型中
  - 以 true 和 false 实例化两个类型, 让同一个泛型 lambda 在编译期选择不同返回值.
  - 先修 无

- [ ] [cute::gcd - 计算公约数选择共用分块粒度](gcd.cu)
  - `cute::gcd` 计算公约数选择共用分块粒度
  - 96 和 64 的最大公约数为 32.
  - 先修 无

- [ ] [cute::abs - 取得标量的绝对值](abs.cu)
  - `cute::abs` 取得标量的绝对值
  - 负数变为正数, 非负值保持不变.
  - 先修 无

- [ ] [is_std_integral - 辨别标准整数类型](is_std_integral.cpp)
  - `is_std_integral` 辨别标准整数类型
  - 接受普通整数和带 const 的整数. CuTe 自身的整数常量包装类型不属于该集合.
  - 先修 [int.cpp](../layout/int.cpp)

- [ ] [thread - 筛选指定 block 中的 lane](thread.cu)
  - `thread` 判断当前 CUDA 线程的线性编号与 block 编号是否等于指定值.
  - 在每个 32 线程块里仅 block 0 的 lane 7 满足 thread(7,0).
  - 先修 无
