# 矩阵布局与维度

先看紧凑布局沿连续轴前进的规则, 再检查主维步长和地址对齐.

- [ ] [FastDivmod · 把线性编号拆成商和余数](fast_divmod.cpp)
  - `FastDivmod` 为固定正除数预计算参数, 之后可重复使用同一个对象求商和余数.
  - 以 5 为一组, 编号 13 对应第 2 组的第 3 项. divmod 返回商并写回余数.
  - 先修 无

- [ ] [FastDivmod::div · 用预计算除数求商](fast_divmod_div.cpp)
  - `FastDivmod::div` 用预计算除数求商
  - 固定除数 5，13 的商为 2。
  - 先修 [fast_divmod.cpp](fast_divmod.cpp)

- [ ] [FastDivmod::divide · 用 divide 接口求商](fast_divmod_divide.cpp)
  - `FastDivmod::divide` 用 divide 接口求商
  - 固定除数 5，14 的商为 2。
  - 先修 [fast_divmod.cpp](fast_divmod.cpp)

- [ ] [FastDivmod::divisor · 读取预计算使用的除数](fast_divmod_divisor.cpp)
  - `FastDivmod::divisor` 读取预计算使用的除数
  - 构造除数为 5 的对象后，divisor 保存 5。
  - 先修 [fast_divmod.cpp](fast_divmod.cpp)
