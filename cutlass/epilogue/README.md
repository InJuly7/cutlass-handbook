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
  - `FloatRoundStyle` 选择舍入到最近值、朝零或其他方向.
  - 最近值和朝零是不同的策略, 这里检查策略选择.
  - 先修 无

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
