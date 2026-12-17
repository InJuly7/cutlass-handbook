# CUTLASS Library 操作发现与运行期描述

运行期类型和布局描述用于选择已注册的操作. 本组主机示例需增加 third-party/cutlass/tools/library/include 头文件目录.

- [ ] [cutlass::library::NumericTypeID · 用运行期值描述元素类型](numeric_type_id.cpp)
  - `cutlass::library::NumericTypeID` 以枚举值标记 Library 操作中各输入、输出和累加元素的类型.
  - 让 A 与 B 共享 FP16 描述, 并核对 FP32 累加类型拥有独立枚举值.
  - 先修 无

- [ ] [cutlass::library::LayoutTypeID · 用运行期值描述矩阵布局](layout_type_id.cpp)
  - `cutlass::library::LayoutTypeID` 以枚举值表达传给 CUTLASS Library 的行主序、列主序等存储约定.
  - 按运行期筛选条件挑出两个列主序操作数的位置.
  - 先修 无

- [ ] [cutlass::library::ComplexTransform · 指定库操作数的共轭标记](complex_transform.cpp)
  - `cutlass::library::ComplexTransform` 用于 CUTLASS Library 运行期描述, 按操作数表达取共轭或直接使用复数值.
  - 同一个复数按两种标记读取时实部相同, 虚部互为相反数.
  - 先修 无
