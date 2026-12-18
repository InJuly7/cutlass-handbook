# 设备接口参数

每次只改变调用中的一个环节. 实际设备算子的线程数量由库配置决定.

- [ ] [Status - 区分成功和失败](status.cpp)
  - `Status` CUTLASS 接口返回的状态码, 需要与 kSuccess 比较.
  - 参数无效时不能按成功处理.
  - 先修 无

- [ ] [Sm90 - 目标架构标签](sm90.cpp)
  - `Sm90` 为模板选择最低计算能力, 不读取当前 GPU.
  - kMinComputeCapability 以主版本乘 10 加次版本表示.
  - 先修 无

- [ ] [cutlassGetStatusString - 把 CUTLASS 状态转换成诊断文本](status_string.cpp)
  - `cutlassGetStatusString` 用于在主机输出运算状态对应的错误信息.
  - 检查成功, 无效问题和无效状态分别产生可区分的诊断.
  - 先修 [status.cpp](status.cpp)
