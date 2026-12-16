# 形状、步长与偏移

先约定坐标 (i,j) 从 0 开始. 形状决定能选哪些坐标, 步长决定每走一步偏移多少. 这里以元素为单位, 不涉及字节地址.

- [ ] [Int · 编译期整数](int.cpp)
  - `Int` 把整数值编码在类型中, 使形状和步长可以在编译期确定
  - _3 是 Int<3> 的别名, _3{} 构造这个类型的值. 普通整数 3 的类型是 int.
  - 先修 无

- [ ] [make_shape / rank / get · 每个轴有多长](make_shape.cpp)
  - `make_shape` 把各轴长度按给定次序组成形状, 不分配元素
  - `rank` 返回最外层轴的数量
  - `get` 按从 0 开始的模板下标取出一项
  - 约定第一轴为行, 第二轴为列. (3,4) 有 3 行 4 列, 合法坐标从 (0,0) 到 (2,3).
  - 先修 [int.cpp](int.cpp)

- [ ] [make_stride · 沿每个轴走一步有多远](make_stride.cpp)
  - `make_stride` 把各轴前进一步时的偏移增量组成步长元组
  - (5,1) 表示下一行加 5, 下一列加 1. 步长不决定有几行几列.
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [make_layout · 坐标如何变成偏移](make_layout.cpp)
  - `make_layout` 把形状和步长组合成可调用的坐标到偏移映射, 本身不持有数据
  - 对这个二维布局, layout(i,j) = i × 5 + j × 1. (2,3) 对应偏移 13, 无需分配数组即可计算.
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

- [ ] [GenRowMajor / GenColMajor / stride · 行主序与列主序](major.cpp)
  - `GenRowMajor` 为形状生成末轴连续的紧凑步长
  - `GenColMajor` 为形状生成首轴连续的紧凑步长
  - `stride` 读取指定轴的步长
  - 对 3×4 的平坦形状, 省略步长时默认首轴连续. 相同坐标 (1,2) 在两种顺序下分别落在 6 和 7.
  - 先修 [make_layout.cpp](make_layout.cpp)

- [ ] [composition · 组合两个布局](composition.cpp)
  - `composition` 组合两个映射, 先用右侧布局算索引, 再交给左侧布局
  - 交换前两轴, 第三轴不动. 对所有坐标验证组合后的 (c,t,s) 与原来的 (t,c,s) 偏移相等.
  - 先修 [major.cpp](major.cpp)

- [ ] [Swizzle · 按位重排偏移](swizzle.cpp)
  - `Swizzle` 用一组偏移位异或另一组位, 改变元素的存放位置
  - composition 先算布局再变换偏移
  - Swizzle<2,0,2> 把行号异或到列号, 验证映射无碰撞
  - 先修 [composition.cpp](composition.cpp)

- [ ] [logical_divide · 拆分布局的轴](logical_divide.cpp)
  - `logical_divide` 按块长拆分轴, 同时保留块内和块间的索引
  - logical_divide 把长度 4 的首维拆成两个 2
  - make_layout 分别组合行列, 注意原首维的低位给列
  - 先修 [size.cpp](size.cpp)
