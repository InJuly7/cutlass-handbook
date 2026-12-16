# 形状、步长与偏移

形状决定坐标范围, 步长决定沿各轴移动一步增加的偏移. 坐标从 0 开始, 偏移以元素为单位.

- [ ] [Int · 编译期整数](int.cpp)
  - `Int` 把整数值编码在类型中, 使形状和步长可以在编译期确定
  - _3 是 Int<3> 的别名, _3{} 构造这个类型的值. 普通整数 3 的类型是 int.
  - 先修 无

- [ ] [min · 限制预览范围](min.cpp)
  - `min` 返回两个算术值中较小的值.
  - 上限设为 8, 长度 3 保留 3, 长度 12 截为 8.
  - 先修 无

- [ ] [max · 比较两段空间需求](max.cpp)
  - `max` 返回两个算术值中较大的值.
  - 两段数据分时复用同一块存储时要容纳较大者. 同时存活的两份数据仍需相加.
  - 先修 无

- [ ] [make_shape · 按轴排列长度](make_shape.cpp)
  - `make_shape` 把各轴长度按给定次序组成形状, 不分配元素
  - 静态长度可以用 _3{} 表示, 动态长度可以用 int 表示. 交换轴顺序会改变形状.
  - 先修 [int.cpp](int.cpp)

- [ ] [Shape · 显式写出形状类型](shape.cpp)
  - `Shape` 指定各轴类型的元组. make_shape 根据参数推导同一种类型.
  - 前一轴是静态长度, 后一轴是运行时整数.
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [rank · 最外层有几个轴](rank.cpp)
  - `rank` 返回最外层轴的数量
  - 嵌套的 (2,3) 在最外层只算一轴.
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [get · 按下标取一项](get.cpp)
  - `get` 按从 0 开始的模板下标取出一项
  - 下标从 0 开始. 多个模板下标可逐层访问嵌套项.
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [make_stride · 沿每个轴走一步有多远](make_stride.cpp)
  - `make_stride` 把各轴前进一步时的偏移增量组成步长元组
  - (5,1) 表示下一行加 5, 下一列加 1. 步长不决定有几行几列.
  - 先修 [get.cpp](get.cpp)

- [ ] [Stride · 显式写出步长类型](stride_type.cpp)
  - `Stride` 在类型中固定部分轴的步长, 其余轴可在运行时给出.
  - 第二个轴步长恒为 1, 第一个轴可传入 5.
  - 先修 [make_stride.cpp](make_stride.cpp)

- [ ] [make_layout · 坐标如何变成偏移](make_layout.cpp)
  - `make_layout` 把形状和步长组合成可调用的坐标到偏移映射, 本身不持有数据
  - 默认步长让首轴连续. 对形状 (3,4), 坐标 (2,3) 的偏移为 2 + 3 × 3 = 11.
  - 显式步长 (5,1) 将同一坐标映射到 2 × 5 + 3 = 13.
  - 传入两个已有布局时, 它们分别成为新布局的两个轴, 各自的偏移相加.
  - 先修 [make_stride.cpp](make_stride.cpp)

- [ ] [size · 有多少个逻辑位置](size.cpp)
  - `size` 返回形状或布局的逻辑元素数, 指定模板下标时只计算该轴
  - size<0> 和 size<1> 分别为 3 和 4. size 是两者的乘积 12, 不把行间空位算进去.
  - 先修 [make_layout.cpp](make_layout.cpp)

- [ ] [cosize · 偏移覆盖多少格](cosize.cpp)
  - `cosize` 度量布局覆盖的偏移跨度, 包含中间空位. 对这里的非空、非负步长布局, 它等于最大元素偏移加 1
  - 同为 3×4, 行步长 4 时连续占 12 格. 行步长 5 时跳过偏移 4 和 9, 最后偏移 13, 共需 14 格.
  - 行步长 0 时三行共用 4 格. cosize 可以小于、等于或大于 size.
  - 先修 [size.cpp](size.cpp)

- [ ] [stride · 读取某一轴的步长](stride.cpp)
  - `stride` 读取指定轴的步长
  - stride<0> 对应行步长, stride<1> 对应列步长.
  - 先修 [make_layout.cpp](make_layout.cpp)

- [ ] [GenRowMajor · 行主序](gen_row_major.cpp)
  - `GenRowMajor` 为形状生成末轴连续的紧凑步长
  - 3×4 的步长是 (4,1), 坐标 (1,2) 落在偏移 6.
  - 先修 [stride.cpp](stride.cpp)

- [ ] [GenColMajor · 列主序](gen_col_major.cpp)
  - `GenColMajor` 为形状生成首轴连续的紧凑步长
  - 3×4 的步长是 (1,3), 坐标 (1,2) 落在偏移 7.
  - 先修 [stride.cpp](stride.cpp)

- [ ] [composition · 组合两个布局](composition.cpp)
  - `composition` 组合两个映射, 先用右侧布局算索引, 再交给左侧布局
  - 交换前两轴, 第三轴不动. 对所有坐标验证组合后的 (c,t,s) 与原来的 (t,c,s) 偏移相等.
  - 先修 [make_layout.cpp](make_layout.cpp)

- [ ] [Swizzle · 按位重排偏移](swizzle.cpp)
  - `Swizzle` 用一组偏移位异或另一组位, 改变元素的存放位置
  - composition 先算布局再变换偏移
  - Swizzle<2,0,2> 把行号异或到列号, 验证映射无碰撞
  - Swizzle<2,3,3> 保留低 3 位, 只交换每组 8 个连续元素所在的位置. 偏移 64 到 71 被映射到 72 到 79.
  - 先修 [composition.cpp](composition.cpp), [gen_row_major.cpp](gen_row_major.cpp)

- [ ] [logical_divide · 拆分布局的轴](logical_divide.cpp)
  - `logical_divide` 按块长拆分轴, 同时保留块内和块间的索引
  - logical_divide 把长度 4 的首维拆成两个 2
  - make_layout 分别组合行列, 注意原首维的低位给列
  - 先修 [size.cpp](size.cpp), [get.cpp](get.cpp)
