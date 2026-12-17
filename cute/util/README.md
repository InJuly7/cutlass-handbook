# CuTe 转发与调试工具

验证 host 和 device 通用的参数转发，以及设备端日志的线程筛选。

- [ ] [cute::forward · 保留转发参数的值类别](forward.cpp)
  - `cute::forward` 在 host 和 device 的模板调用中按推导出的类型转发实参。
  - 同一个转发函数将左值送到左值重载，将临时值送到右值重载。
  - 先修 无

- [ ] [cute::move · 允许接收方取得资源](move.cpp)
  - `cute::move` 把表达式转换成右值引用，使移动构造函数可用。
  - 从具名所有者初始化另一个所有者，核对指针和存储值已经转移。
  - 先修 无

- [ ] [thread0 · 只让整个网格的首线程执行](thread0.cu)
  - `thread0` 在设备端只选中第一个 block 的第一个线程。
  - 两个 block 各启动一个 warp，只允许索引 0 的线程写 1。
  - CUDA 目标架构 `sm_90a`
  - 先修 无
