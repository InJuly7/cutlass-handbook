# 矩阵布局与维度

先看紧凑布局沿连续轴前进的规则, 再检查主维步长和地址对齐.

- [ ] [FastDivmod - 把线性编号拆成商和余数](fast_divmod.cu)
  - `FastDivmod` 为固定正除数预计算参数, 之后可重复使用同一个对象求商和余数.
  - 主机构造固定除数 5 的对象; 32 个 GPU 线程把编号拆为商和余数.
  - 先修 无

- [ ] [FastDivmod::divmod - 返回商并写回余数](fast_divmod_mod.cu)
  - `FastDivmod::divmod` 以返回值传递商, 引用参数接收余数.
  - warp 中每个线程用固定除数 5 计算其编号的商与余数.
  - 先修 [fast_divmod.cu](fast_divmod.cu)

- [ ] [FastDivmod::div - 用预计算除数求商](fast_divmod_div.cu)
  - `FastDivmod::div` 用预计算除数求商
  - 固定除数 5, 13 的商为 2.
  - 先修 [fast_divmod.cu](fast_divmod.cu)

- [ ] [FastDivmod::divide - 用 divide 接口求商](fast_divmod_divide.cu)
  - `FastDivmod::divide` 用 divide 接口求商
  - 固定除数 5, 14 的商为 2.
  - 先修 [fast_divmod.cu](fast_divmod.cu)

- [ ] [FastDivmod::divisor - 读取预计算使用的除数](fast_divmod_divisor.cu)
  - `FastDivmod::divisor` 读取预计算使用的除数
  - 构造除数为 5 的对象后, divisor 保存 5.
  - 先修 [fast_divmod.cu](fast_divmod.cu)
