# 形状, 步长与偏移

形状决定坐标范围, 步长决定沿各轴移动一步增加的偏移. 坐标从 0 开始, 偏移以元素为单位.

- [x] [Int - 编译期整数](int.cpp)
  - `Int` 把整数值编码在类型中, 使形状和步长可以在编译期确定
  - _3 是 Int<3> 的别名, _3{} 构造这个类型的值. 普通整数 3 的类型是 int.
  - 先修 无

- [x] [min - 限制预览范围](min.cu)
  - `min` 返回两个算术值中较小的值.
  - 上限设为 8, 长度 3 保留 3, 长度 12 截为 8.
  - 先修 无

- [x] [max - 比较两段空间需求](max.cu)
  - `max` 返回两个算术值中较大的值.
  - 两段数据分时复用同一块存储时要容纳较大者. 同时存活的两份数据仍需相加.
  - 先修 无

- [x] [make_shape - 按轴排列长度](make_shape.cu)
  - `make_shape` 把各轴长度按给定次序组成形状, 不分配元素
  - 静态长度可以用 _3{} 表示, 动态长度可以用 int 表示. 交换轴顺序会改变形状.
  - 先修 [int.cpp](int.cpp)

- [x] [rank - 最外层有几个轴](rank.cu)
  - `rank` 返回最外层轴的数量
  - 嵌套的 (2,3) 在最外层只算一轴.
  - 先修 [make_shape.cu](make_shape.cu)

- [x] [get - 按下标取一项](get.cu)
  - `get` 按从 0 开始的模板下标取出一项
  - 下标从 0 开始. 多个模板下标可逐层访问嵌套项.
  - 先修 [make_shape.cu](make_shape.cu)

- [x] [Shape - 显式写出形状类型](shape.cu)
  - `Shape` 指定各轴类型的元组. make_shape 根据参数推导同一种类型.
  - 前一轴是静态长度 3, 后一轴随 lane 编号变化, 类型仍为 int.
  - 先修 [make_shape.cu](make_shape.cu), [get.cu](get.cu)

- [x] [make_stride - 沿每个轴走一步有多远](make_stride.cu)
  - `make_stride` 把各轴前进一步时的偏移增量组成步长元组
  - (5,1) 表示下一行加 5, 下一列加 1. 步长不决定有几行几列.
  - 先修 [get.cu](get.cu)

- [x] [Stride - 显式写出步长类型](stride_type.cu)
  - `Stride` 在类型中固定部分轴的步长, 其余轴可在运行时给出.
  - 第二轴步长恒为 1, 第一轴步长为运行时整数 lane+1.
  - 先修 [make_stride.cu](make_stride.cu)

- [x] [make_layout - 坐标如何变成偏移](make_layout.cu)
  - `make_layout` 把形状和步长组合成可调用的坐标到偏移映射, 本身不持有数据
  - 默认步长让首轴连续. 对形状 (3,4), 坐标 (2,3) 的偏移为 2 + 3 * 3 = 11.
  - 显式步长 (5,1) 将同一坐标映射到 2 * 5 + 3 = 13.
  - 传入两个已有布局时, 它们分别成为新布局的两个轴, 各自的偏移相加.
  - 先修 [make_stride.cu](make_stride.cu)

- [x] [size - 有多少个逻辑位置](size.cu)
  - `size` 返回形状或布局的逻辑元素数, 指定模板下标时只计算该轴
  - size<0> 和 size<1> 分别为 3 和 4. size 是两者的乘积 12, 不把行间空位算进去.
  - 先修 [make_layout.cu](make_layout.cu)

- [x] [cosize - 偏移覆盖多少格](cosize.cu)
  - `cosize` 度量布局覆盖的偏移跨度, 包含中间空位. 对这里的非空, 非负步长布局, 它等于最大元素偏移加 1
  - 同为 3x4, 行步长 4 时连续占 12 格. 行步长 5 时跳过偏移 4 和 9, 最后偏移 13, 共需 14 格.
  - 行步长 0 时三行共用 4 格. cosize 可以小于, 等于或大于 size.
  - 先修 [size.cu](size.cu)

- [x] [stride - 读取某一轴的步长](stride.cu)
  - `stride` 读取指定轴的步长
  - stride<0> 对应行步长, stride<1> 对应列步长.
  - 先修 [make_layout.cu](make_layout.cu)

- [x] [GenRowMajor - 行主序](gen_row_major.cu)
  - `GenRowMajor` 为形状生成末轴连续的紧凑步长
  - 3x4 的步长是 (4,1), 坐标 (1,2) 落在偏移 6.
  - 先修 [stride.cu](stride.cu)

- [x] [GenColMajor - 列主序](gen_col_major.cu)
  - `GenColMajor` 为形状生成首轴连续的紧凑步长
  - 3x4 的步长是 (1,3), 坐标 (1,2) 落在偏移 7.
  - 先修 [stride.cu](stride.cu)

- [x] [composition - 组合两个布局](composition.cu)
  - `composition` 组合两个映射, 先用右侧布局算索引, 再交给左侧布局
  - 交换前两轴, 第三轴不动. 对所有坐标验证组合后的 (c,t,s) 与原来的 (t,c,s) 偏移相等.
  - 先修 [make_layout.cu](make_layout.cu)

- [x] [组合 - Warp 搬运视图与矩阵转置](composition_examples.cpp)
  - Global Memory 的 (16,16):(1,64) 与嵌套坐标布局复合, 得到 ((4,4),(2,8)):((1,4),(64,128)).
  - 带 padding 的 (16,8):(12,1) 与转置逻辑布局 (8,16):(16,1) 复合, 得到 (8,16):(1,12).
  - 先修 [composition.cu](composition.cu), [shape.cu](shape.cu), [stride_type.cu](stride_type.cu)

- [ ] [Swizzle - 按位重排偏移](swizzle.cu)
  - `Swizzle` 用一组偏移位异或另一组位, 改变元素的存放位置
  - composition 先算布局再变换偏移
  - Swizzle<2,0,2> 把行号异或到列号, 验证映射无碰撞
  - Swizzle<2,3,3> 保留低 3 位, 只交换每组 8 个连续元素所在的位置. 偏移 64 到 71 被映射到 72 到 79.
  - 先修 [composition.cu](composition.cu), [gen_row_major.cu](gen_row_major.cu)

- [ ] [logical_divide - 拆分布局的轴](logical_divide.cu)
  - `logical_divide` 按块长拆分轴, 同时保留块内和块间的索引
  - logical_divide 把长度 4 的首维拆成两个 2
  - make_layout 分别组合行列, 注意原首维的低位给列
  - 先修 [size.cu](size.cu), [get.cu](get.cu)

- [ ] [cute::Layout - 显式指定布局类型](layout.cu)
  - `cute::Layout` 用形状类型和步长类型描述从坐标到偏移的映射. 静态布局可以默认构造.
  - 形状 (2,3) 配步长 (3,1), 类型与 make_layout 推导的结果一致.
  - 先修 [shape.cu](shape.cu), [stride_type.cu](stride_type.cu), [make_layout.cu](make_layout.cu)

- [ ] [cosize_v - 按类型确定存储跨度](cosize_v.cu)
  - `cosize_v` 在编译期读取静态布局的偏移跨度, 可直接用作数组长度.
  - 2x3 的两行起点相隔 4, 最后一个元素偏移为 6, 总跨度为 7.
  - 各线程分配 7 个元素的私有数组, 可直接写入布局最后一个偏移 6.
  - 先修 [layout.cu](layout.cu), [cosize.cu](cosize.cu)

- [ ] [cute::shape - 从布局取回形状](shape_of.cu)
  - `cute::shape` 读取布局各轴的长度或指定子轴的形状, 不把步长算进长度.
  - 步长 (8,1) 不改变 (3,4) 的逻辑范围.
  - 先修 [make_layout.cu](make_layout.cu)

- [ ] [ceil_div - 计算覆盖范围所需的块数](ceil_div.cu)
  - `ceil_div` 对非负长度和正块长计算向上取整的商, 也可逐轴处理形状.
  - 长度 17 分成 8 个元素一块需要 3 块, 长度 16 恰好需要 2 块.
  - 先修 [make_shape.cu](make_shape.cu)

- [ ] [round_up - 补齐到指定倍数](round_up.cu)
  - `round_up` 返回不小于给定长度的最小对齐倍数.
  - 17 向上对齐到 8 的倍数得到 24. 先求块数再乘块长得到相同结果.
  - 先修 [ceil_div.cu](ceil_div.cu)

- [ ] [take - 截取连续的轴](take.cu)
  - `take` 保留下标属于半开区间 [B,E) 的项, 不包含 E.
  - 对 (M,N,K) 取 [0,2) 得到 (M,N), 取 [1,3) 得到 (N,K).
  - 先修 [make_shape.cu](make_shape.cu)

- [ ] [LayoutRight - 末轴连续的紧凑布局](layout_right.cu)
  - `LayoutRight` 为 make_layout 选择末轴连续的步长, 与 GenRowMajor 为同一类型.
  - 3x4 的坐标 (1,2) 对应偏移 6.
  - 先修 [gen_row_major.cu](gen_row_major.cu)

- [ ] [coalesce - 合并可线性表达的相邻模式](coalesce.cu)
  - `coalesce` 简化布局层次, 保持按逻辑线性索引访问时的偏移.
  - 紧凑的 4x2 视图合成一轴. 第二轴带填充时保留两轴, 每个逻辑索引仍映射到原地址.
  - 第二参数给出各顶层模式的 profile. 对 (2,(3,4)) 按 (1,1) 分别合并, 得到 (2,12), 保持两轴以及原偏移.
  - 先修 [make_layout.cu](make_layout.cu), [rank.cu](rank.cu), [size.cu](size.cu), [make_stride.cu](make_stride.cu)

- [ ] [conditional_return - 按布局条件选择不同返回类型](conditional_return.cu)
  - `conditional_return` 用编译期布尔条件选择一个返回值, 允许两个分支拥有不同的类型.
  - 为零步长选择静态零, 为普通步长保留运行时整数. 核对选出的值与类型.
  - 先修 [int.cpp](int.cpp), [make_stride.cu](make_stride.cu)

- [ ] [flatten - 展开层次形状和布局](flatten.cu)
  - `flatten` 按原有顺序移除 mode 内的元组层次. 展开布局时形状与步长同步展开.
  - 用三个展开后的轴核对原有的嵌套坐标, 并验证每点仍映射到原偏移.
  - 先修 [rank.cu](rank.cu), [make_layout.cu](make_layout.cu), [get.cu](get.cu)

- [ ] [make_tuple - 保留异构值的元组类型](make_tuple.cu)
  - `make_tuple` 构造 CuTe 异构元组. 静态整数保留其类型, 运行期整数保留值.
  - 读取由静态常量, 普通整数和嵌套元组构成的三个位置.
  - 先修 [get.cu](get.cu)

- [ ] [cute::is_valid - 探测某个表达式能否实例化](is_valid.cpp)
  - `cute::is_valid` 返回编译期布尔结果. 可以先创建可复用的探测器, 也可以同时传入被探测参数.
  - 检测有无 stride 成员的两个类型, 并核对单次调用与探测器结果一致.
  - 先修 无

- [ ] [cute::Underscore - 切片时保留一个维度](underscore.cu)
  - `cute::Underscore` 用 Underscore 类型占位, 表示保留整个坐标轴.
  - 对 2x3 布局选择不同的固定坐标, 依次保留长度为 2 和 3 的轴.
  - 先修 [make_layout.cu](make_layout.cu), [make_shape.cu](make_shape.cu), [size.cu](size.cu)

- [ ] [cute::array - 固定长度容器也支持零元素模式](array.cu)
  - `cute::array` 固定长度容器也支持零元素模式
  - 读取普通 CuTe 数组的元素和长度. 零长度数组可参与模板实例化, begin 和 end 相等.
  - 先修 无

- [ ] [cute::index_sequence - 用类型携带编译期下标包](index_sequence.cpp)
  - `cute::index_sequence` 用类型携带编译期下标包
  - 在不需要运行期数组的情况下区分不同的下标包, 并检查相同下标产生同一类型.
  - 先修 无

- [ ] [cute::make_index_sequence - 生成从零到上界之前的编译期下标](make_index_sequence.cpp)
  - `cute::make_index_sequence` 生成从零到上界之前的编译期下标
  - 对 N=4 验证类型包含 0, 1, 2, 3, 供模板参数包展开使用.
  - 先修 [index_sequence.cpp](index_sequence.cpp)

- [ ] [CUTE_STATIC_V - 从静态表达式读取编译期整数](static_v.cpp)
  - `CUTE_STATIC_V` 从静态表达式读取编译期整数
  - 形状中两个轴相乘得到静态大小, 可作为普通 constexpr 整数使用.
  - 先修 [size.cu](size.cu), [make_shape.cu](make_shape.cu), [int.cpp](int.cpp)

- [ ] [CUTE_STATIC_ASSERT_V - 检查静态布尔表达式](static_assert_v.cpp)
  - `CUTE_STATIC_ASSERT_V` 检查静态布尔表达式
  - 对 CuTe 静态形状的大小和轴数进行编译期断言.
  - 先修 [size.cu](size.cu), [rank.cu](rank.cu), [make_shape.cu](make_shape.cu)

- [ ] [Layout::rank - 读取布局最外层轴数](layout_rank.cpp)
  - `Layout::rank` 读取布局最外层轴数
  - 普通二维布局与含嵌套轴的二维布局都具有 rank 2.
  - 先修 [layout.cu](layout.cu), [rank.cu](rank.cu), [make_shape.cu](make_shape.cu)

- [ ] [append - 在尾部追加模式或补齐秩](append.cu)
  - `append` 在元组或布局尾部添加模式; 指定目标秩时补齐缺少的模式.
  - 把二维形状补成三维时, 新增的批次长度为 1. 已有三个轴时不追加.
  - 布局重载同时追加形状和步长. (3):(1) 与 (4):(3) 追加后映射 (2,3) 到 11; 再追加一轴得到偏移 23.
  - 先修 [make_shape.cu](make_shape.cu), [make_layout.cu](make_layout.cu)

- [ ] [blocked_product - 按轴保留块内与块间坐标的层次](blocked_product.cu)
  - `blocked_product` 按轴保留块内与块间坐标的层次
  - 重复 2x2 的块, 结果仍为两个顶层轴. 每个轴同时含块内和块索引, 验证一处非零坐标.
  - 二维块的每个轴先走块内坐标, 再走块间编号, 所得偏移为块内偏移加上块大小乘块号.
  - 先修 [shape.cu](shape.cu), [make_layout.cu](make_layout.cu), [make_tuple.cu](make_tuple.cu), [rank.cu](rank.cu), [size.cu](size.cu)

- [ ] [congruent - 比较轴的嵌套结构](congruent.cu)
  - `congruent` 检查两个描述的树形结构是否相同, 不比较每个叶子的数值.
  - (3,4) 与步长 (8,1) 结构一致. (3,(2,2)) 和平坦的 (3,4) 不一致.
  - 先修 [make_shape.cu](make_shape.cu), [make_stride.cu](make_stride.cu)

- [ ] [flat_product - 把块内模式与块间模式展开到同一层](flat_product.cu)
  - `flat_product` 把块内模式与块间模式展开到同一层
  - 按两个轴复制 2x2 的块, 验证结果有四个顶层模式, 每个顶层模式分别表示块内或块间坐标.
  - 按模式 tiler 的块内, 块间坐标全部展开成四个顶层轴. 对块内 (1,3) 和块间 (2,1), 偏移为 5+3+20+30=58.
  - 先修 [shape.cu](shape.cu), [make_layout.cu](make_layout.cu), [rank.cu](rank.cu), [size.cu](size.cu), [make_tuple.cu](make_tuple.cu), [make_stride.cu](make_stride.cu)

- [ ] [cute::group - 把相邻布局模式收进一个坐标](group.cu)
  - `cute::group` 将半开区间 [B,E) 的模式组合成一个顶层模式, 同时保留对应形状和步长.
  - 把原布局头两轴合成嵌套坐标, 核对 rank 变化与相同物理地址.
  - 先修 [make_layout.cu](make_layout.cu), [rank.cu](rank.cu), [make_tuple.cu](make_tuple.cu)

- [ ] [idx2crd - 把线性索引分解成坐标](idx2crd.cu)
  - `idx2crd` 在紧凑形状中还原坐标. 默认首轴变化最快, 也支持显式紧凑步长.
  - 同一索引 13 在 4x8 形状的两种紧凑步长下还原为 (1, 3) 和 (1, 5).
  - 层次形状 (2,(3,4)) 下, 线性编号 17 或顶层平坦坐标 (1,8) 还原为 (1,(2,2)).
  - 先修 [make_shape.cu](make_shape.cu), [make_stride.cu](make_stride.cu), [make_tuple.cu](make_tuple.cu), [get.cu](get.cu)

- [ ] [is_static - 检查长度是否编码在类型中](is_static.cu)
  - `is_static` 判断类型是否为静态描述, 常用于要求编译期已知的布局.
  - 两个形状数值相同. 用 int 表示行数后, 即使值是常量 3, 类型也不再是静态形状.
  - 先修 [make_shape.cu](make_shape.cu)

- [ ] [left_inverse - 在布局像集上恢复逻辑坐标](left_inverse.cu)
  - `left_inverse` 在布局像集上恢复逻辑坐标
  - 验证含空洞的静态布局满足 inverse(layout(i)) 等于 i. 只遍历实际能产生的物理偏移.
  - 先修 [shape.cu](shape.cu), [stride_type.cu](stride_type.cu), [make_layout.cu](make_layout.cu)

- [ ] [logical_product - 将基础布局按互补偏移复制到多个块](logical_product.cu)
  - `logical_product` 将基础布局按互补偏移复制到多个块
  - 两个块里的元素都保持步长 2. 互补偏移 1 填入第一个块留下的空位.
  - 每个轴独立乘积, 两个顶层模式分别接收 (块内,块间) 坐标. 对块内 (1,3) 和块间 (2,1), 偏移为 5+3+20+30=58.
  - 先修 [make_layout.cu](make_layout.cu), [make_tuple.cu](make_tuple.cu), [make_stride.cu](make_stride.cu)

- [ ] [max_common_vector - 计算两个布局共同支持的连续向量长度](max_common_vector.cu)
  - `max_common_vector` 计算两个布局共同支持的连续向量长度
  - 同一个列优先布局可共同连续访问 4 个元素, 改为另一布局沿第二轴连续后, 只剩 1 个.
  - 先修 [shape.cu](shape.cu), [stride_type.cu](stride_type.cu), [make_layout.cu](make_layout.cu)

- [ ] [prepend - 在前端拼入或填充模式](prepend.cu)
  - `prepend` 在元组前端拼入值或填充到指定 rank. 布局重载同步处理形状和步长.
  - 核对元组尾部顺序, 再验证布局前端填充同时保留各模式的形状和步长.
  - 先修 [make_tuple.cu](make_tuple.cu), [get.cu](get.cu), [make_layout.cu](make_layout.cu)

- [ ] [recast_layout - 按新元素宽度重解释布局](recast_layout.cu)
  - `recast_layout` 按新元素宽度重解释布局
  - 把每行 8 个 16 位元素重解释成 4 个 32 位元素. 检查 shape 减半, 行步长减半, 字节位置保持一致.
  - 先修 [shape.cu](shape.cu), [stride_type.cu](stride_type.cu), [make_layout.cu](make_layout.cu), [size.cu](size.cu)

- [ ] [cute::replace - 替换形状或步长的一个轴](replace.cu)
  - `cute::replace` 按编译期下标替换一个轴, 保留其他轴的值和结构.
  - 替换第二轴的嵌套形状, 核对两侧的静态轴保持原值.
  - 布局重载替换整个模式的形状与步长; 将第二轴换成 (4):(5) 后, (1,3) 对应偏移 16, 原布局保持原值.
  - 先修 [make_shape.cu](make_shape.cu), [make_layout.cu](make_layout.cu)

- [ ] [right_inverse - 反求紧凑偏移对应的输入编号](right_inverse.cu)
  - `right_inverse` 为原布局可连续覆盖的偏移段构造右逆, 使 layout(inverse(i)) 等于 i.
  - 紧凑行主布局对所有偏移可逆. 行间存在填充时, 右逆只覆盖起始的连续段.
  - 先修 [make_stride.cu](make_stride.cu), [size.cu](size.cu), [coalesce.cu](coalesce.cu)

- [x] [组合 - 左逆与右逆的四种布局](inverse_examples.cpp)
  - 左逆分别验证紧凑布局和含 padding 布局的 shape 与 stride.
  - 右逆分别验证 Warp 线程与元素的嵌套布局和存在空洞时的连续可逆前缀.
  - 先修 [left_inverse.cu](left_inverse.cu), [right_inverse.cu](right_inverse.cu)

- [ ] [upcast - 把布局转换为宽元素单位](upcast.cu)
  - `upcast` 按元素宽度比调整布局, 压缩连续轴并以新元素字节宽度表示其他轴的步长.
  - 连续轴的长度除以 2, 跨行步长按新单位除以 2, 广播步长保持 0.
  - 先修 [make_layout.cu](make_layout.cu), [size.cu](size.cu), [stride.cu](stride.cu)

- [ ] [cute::is_integral - 同时识别运行期整数与静态整数](cute_is_integral.cpp)
  - `cute::is_integral` 识别 CuTe 坐标运算可以使用的整数类型
  - 普通 int 与编译期常量都满足 CuTe 的整数判定. 标准整型 trait 只识别前者.
  - 先修 [int.cpp](int.cpp)

- [ ] [cute::is_constant - 区分静态整数与运行时值](is_constant.cpp)
  - `cute::is_constant` 判断类型是否携带指定的编译期整数, 接收引用和 const 修饰.
  - 运行时整数与静态 _1 数值相同, 只有静态类型符合谓词.
  - 先修 [int.cpp](int.cpp)

- [ ] [cute::product_each - 把嵌套形状每个顶层轴压成长度](product_each.cu)
  - `cute::product_each` 分别求每个顶层轴的叶子乘积, 保留顶层轴数.
  - 嵌套形状 ((2,3),(4,5)) 的各顶层模式分别包含 6 和 20 个位置, 返回形状 (6,20).
  - 先修 [make_shape.cu](make_shape.cu)

- [ ] [make_arithmetic_tuple - 直接构造支持逐轴运算的坐标](make_arithmetic_tuple.cu)
  - `make_arithmetic_tuple` 从各个坐标值构造 ArithmeticTuple, 支持编译期和运行期值的逐轴加减.
  - 使用静态整数与运行期整数构造两个坐标, 检查相加后各轴的实际值.
  - 先修 [get.cu](get.cu), [int.cpp](int.cpp)

- [ ] [ScaledBasis - 把标量附到分层坐标指定的叶子位置](scaled_basis.cu)
  - `ScaledBasis` 把标量附到分层坐标指定的叶子位置
  - ScaledBasis<int,1>{7} 加到坐标 (0,0) 后, 只有第 1 轴变为 7.
  - E<0> 是系数为 1, 位置为第 0 轴的 ScaledBasis 别名.
  - 先修 [make_arithmetic_tuple.cu](make_arithmetic_tuple.cu), [get.cu](get.cu)

- [ ] [Layout::get_flat_coord - 把存储偏移转换为逐轴坐标](get_flat_coord.cu)
  - `Layout::get_flat_coord` 用布局的步长反算坐标, 并把层次模式压到每个顶层轴的一个整数.
  - 嵌套轴与另一轴交错, 按逻辑序号遍历并核对反算的两个顶层坐标.
  - 先修 [make_layout.cu](make_layout.cu), [get.cu](get.cu), [rank.cu](rank.cu)

- [ ] [Layout::get_hier_coord - 从紧凑布局的偏移反算分层坐标](get_hier_coord.cu)
  - `Layout::get_hier_coord` 从紧凑布局的偏移反算分层坐标
  - 输入连续偏移 17, 恢复分层坐标 ((1,2),2), 并用原布局映射回 17.
  - 先修 [shape.cu](shape.cu), [stride_type.cu](stride_type.cu), [get.cu](get.cu), [make_layout.cu](make_layout.cu)

- [ ] [Layout::with_shape - 按线性坐标重新解释布局](with_shape.cu)
  - `Layout::with_shape` 按线性坐标重新解释布局
  - 把长度 6, 步长 2 的布局重解释为 2x3. 新 shape 的线性坐标 i 对应相同偏移 2i.
  - 先修 [shape.cu](shape.cu), [make_layout.cu](make_layout.cu), [rank.cu](rank.cu)

- [ ] [ArithmeticTupleIterator - 把坐标作为迭代器值](arithmetic_tuple_iterator.cu)
  - `ArithmeticTupleIterator` 保存一个支持逐轴加法的坐标; 解引用返回坐标, 偏移按轴相加.
  - 从 (3,5) 偏移 (2,4) 得到 (5,9), 原迭代器位置仍为 (3,5).
  - 先修 [make_arithmetic_tuple.cu](make_arithmetic_tuple.cu), [get.cu](get.cu)

- [ ] [make_inttuple_iter - 用坐标元组作为迭代器的元素](make_inttuple_iter.cu)
  - `make_inttuple_iter` 用坐标元组作为迭代器的元素
  - 迭代器起点保存坐标 (3,5), 索引 (2,4) 按轴相加并返回 (5,9).
  - 也可传入普通整数元组, 构造的迭代器仍支持逐轴相加.
  - 先修 [arithmetic_tuple_iterator.cu](arithmetic_tuple_iterator.cu), [make_arithmetic_tuple.cu](make_arithmetic_tuple.cu), [get.cu](get.cu), [make_tuple.cu](make_tuple.cu)

- [ ] [Layout::get_1d_coord - 偏移反算线性逻辑坐标](get_1d_coord.cu)
  - `Layout::get_1d_coord` 从实际偏移反算按首轴连续顺序编号的逻辑坐标.
  - 行主序布局 (3,4):(4,1) 的物理偏移 6 对应坐标 (1,2), 逻辑编号为 7.
  - 对任意合法线性逻辑坐标 i, 逆映射 layout(i) 返回 i.
  - 先修 [get_hier_coord.cu](get_hier_coord.cu), [make_stride.cu](make_stride.cu)

- [ ] [basis_value - 取坐标基向量的系数](basis_value.cu)
  - `basis_value` 对 ScaledBasis 返回其标量系数, 对普通标量返回自身.
  - 第 1 轴上系数为 7 的基向量取出 7; 普通整数 5 保持为 5.
  - 先修 [scaled_basis.cu](scaled_basis.cu)

- [ ] [compatible - 检查形状能否细分](compatible.cu)
  - `compatible` 检查左侧形状能否被右侧形状按层级细分, 左侧单个整数可匹配右侧同样总大小的嵌套模式.
  - (6,4) 可细分为 ((2,3),4), 逆方向不成立; 不同大小也不兼容.
  - 先修 [make_shape.cu](make_shape.cu), [congruent.cu](congruent.cu)

- [ ] [complement - 补齐布局覆盖的偏移](complement.cu)
  - `complement` 构造互补布局, 使原布局与互补布局相加覆盖指定连续偏移范围.
  - 原布局 (2):(2) 访问 0, 2; 补到范围 4 后, 互补布局提供 0, 1. 组合覆盖 0~3.
  - 目标范围可用形状表达, (2,2) 的元素总数 4 对应同一互补偏移.
  - 先修 [make_layout.cu](make_layout.cu), [size.cu](size.cu)

- [x] [组合 - Complement 与 Concat 的 Warp 搬运布局](complement_examples.cpp)
  - FP16/BF16 的 32x16 tile 中, 单线程布局 (8,2):(1,256) 的互补布局为 32:8.
  - FP32 的 16x16 tile 中, 单线程布局 (4,2):(1,16) 的互补布局为 (4,8):(4,32).
  - 将互补布局与单线程布局通过 make_layout 组合, 验证完整 Thread-Value Layout.
  - 先修 [complement.cu](complement.cu), [shape.cu](shape.cu), [stride_type.cu](stride_type.cu)

- [ ] [crd2idx - 坐标换算成线性偏移](crd2idx.cu)
  - `crd2idx` 根据坐标, 形状和步长计算线性索引; 省略步长时首轴连续.
  - (1,3) 在形状 (4,8) 下默认偏移为 13, 行主序步长 (8,1) 时偏移为 11.
  - 嵌套形状 (2,(3,4)) 的逻辑编号 17 和坐标 (1,(2,2)) 在带填充步长下都对应物理偏移 21.
  - 先修 [make_tuple.cu](make_tuple.cu), [make_stride.cu](make_stride.cu)

- [ ] [depth - 形状的嵌套层数](depth.cu)
  - `depth` 返回整数元组或布局的最大嵌套深度; 单个整数为 0.
  - 整数, 平坦形状, 嵌套形状的深度依次为 0, 1, 2.
  - 先修 [make_shape.cu](make_shape.cu), [rank.cu](rank.cu)

- [ ] [downcast - 用更窄元素的单位描述布局](downcast.cu)
  - `downcast` 把布局的元素宽度缩小 N 倍, 连续轴长度增大, 其他步长乘 N.
  - (4,3):(1,6) 的元素宽度减半后, 形状变为 (8,3), 步长变为 (1,12).
  - 先修 [upcast.cu](upcast.cu), [stride.cu](stride.cu), [size.cu](size.cu)

- [ ] [max_alignment - 布局允许的元素对齐因子](max_alignment.cu)
  - `max_alignment` 计算静态形状和步长允许的最大对齐因子, 以元素数为单位.
  - 连续轴长度 8, 下一轴步长 16 时因子为 8; 下一轴步长 12 时因子为 4.
  - 先修 [make_layout.cu](make_layout.cu), [coalesce.cu](coalesce.cu)

- [ ] [max_common_layout - 两布局可共用的连续索引段](max_common_layout.cu)
  - `max_common_layout` 提取两个布局共享的静态连续向量对应的逻辑坐标映射.
  - 相同首轴连续布局共有 4 个连续元素; 首轴连续与末轴连续布局仅共享单元素映射.
  - 先修 [make_layout.cu](make_layout.cu), [max_common_vector.cu](max_common_vector.cu), [size.cu](size.cu)

- [ ] [print_layout - 打印坐标到偏移的表格](print_layout.cu)
  - `print_layout` 将秩为 2 的布局按行列坐标打印为偏移表.
  - 形状 (2,3), 步长 (4,1) 的两行分别显示 0 1 2 和 4 5 6; 只让 lane 0 输出.
  - 先修 [make_layout.cu](make_layout.cu)

- [ ] [raked_product - 将布局块交错展开](raked_product.cu)
  - `raked_product` 按模式组织块内与块间坐标, 块间子模式放在块内子模式之前.
  - 两个长度 2 的紧凑布局交错相乘, 顶层坐标子模式为 (block id, inner id), 偏移为 2*block+inner.
  - 二维交错布局中每个轴先走块编号, 再走块内坐标; 块间坐标变快, 仍覆盖 16 个偏移.
  - 先修 [logical_product.cu](logical_product.cu), [make_tuple.cu](make_tuple.cu)

- [ ] [zipped_product - 将逐模式乘积的块坐标归组](zipped_product.cu)
  - `zipped_product` 对每个模式做逻辑乘积, 再把块内模式归为一组, 把块间模式归为另一组.
  - 2x2 的块与两个 2 长度的分块布局构成 4x4 元素; 坐标按块内与块间两组输入.
  - 按模式 tiler 可将两个块内坐标放入第一组, 两块间坐标放入第二组. 对块内 (1,3) 和块间 (2,1), 偏移为 5+3+20+30=58.
  - 先修 [logical_product.cu](logical_product.cu), [rank.cu](rank.cu), [make_tuple.cu](make_tuple.cu), [make_stride.cu](make_stride.cu)

- [ ] [tiled_product - 保留块内组并展开块间模式](tiled_product.cu)
  - `tiled_product` 在 zipped_product 的基础上将块间坐标展开成各个顶层轴.
  - 块内坐标 (1,1), 两个块间坐标 (1,1) 映射到偏移 15; 顶层秩为 3.
  - 按模式 tiler 的块间坐标作为两个独立的顶层轴. 对块内 (1,3) 和块间 (2,1), 偏移为 5+3+20+30=58.
  - 先修 [zipped_product.cu](zipped_product.cu), [make_tuple.cu](make_tuple.cu), [make_stride.cu](make_stride.cu)
