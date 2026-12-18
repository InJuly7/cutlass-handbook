# CuTe 转发与调试工具

验证 host 和 device 通用的参数转发，以及设备端日志的线程筛选。

- [ ] [thread0 · 只让整个网格的首线程执行](thread0.cu)
  - `thread0` 在设备端只选中第一个 block 的第一个线程。
  - 两个 block 各启动一个 warp，只允许索引 0 的线程写 1。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [cute::for_each · 将同一操作应用到元组的各轴](for_each.cpp)
  - `cute::for_each` 遍历元组的顶层元素，并按顺序调用传入的函数。
  - 分别核对每次调用收到的值和调用次数。
  - 先修 [make_tuple.cpp](../layout/make_tuple.cpp)

- [ ] [make_int_sequence · 核对长度 3 的 int 序列从 0 开始, 长度 0 产生空序列](make_int_sequence.cpp)
  - `make_int_sequence` 核对长度 3 的 int 序列从 0 开始, 长度 0 产生空序列
  - 核对长度 3 的 int 序列从 0 开始, 长度 0 产生空序列.
  - 先修 无

- [ ] [bool_constant · 把布尔值保留在类型中](bool_constant.cpp)
  - `bool_constant` 把布尔值保留在类型中
  - 以 true 和 false 实例化两个类型, 让同一个泛型 lambda 在编译期选择不同返回值.
  - 先修 无

- [ ] [cute::gcd · 计算公约数选择共用分块粒度](gcd.cpp)
  - `cute::gcd` 计算公约数选择共用分块粒度
  - 96 和 64 的最大公约数为 32。
  - 先修 无

- [ ] [cute::abs · 取得标量的绝对值](abs.cpp)
  - `cute::abs` 取得标量的绝对值
  - 负数变为正数，非负值保持不变。
  - 先修 无
