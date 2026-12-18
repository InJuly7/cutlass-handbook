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

- [ ] [cute::Layout · 显式指定布局类型](layout.cpp)
  - `cute::Layout` 用形状类型和步长类型描述从坐标到偏移的映射. 静态布局可以默认构造.
  - 形状 (2,3) 配步长 (3,1), 类型与 make_layout 推导的结果一致.
  - 先修 [shape.cpp](shape.cpp), [stride_type.cpp](stride_type.cpp), [make_layout.cpp](make_layout.cpp)

- [ ] [is_static · 检查长度是否编码在类型中](is_static.cpp)
  - `is_static` 判断类型是否为静态描述, 常用于要求编译期已知的布局.
  - 两个形状数值相同. 用 int 表示行数后, 即使值是常量 3, 类型也不再是静态形状.
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [cosize_v · 按类型确定存储跨度](cosize_v.cpp)
  - `cosize_v` 在编译期读取静态布局的偏移跨度, 可直接用作数组长度.
  - 2×3 的两行起点相隔 4, 最后一个元素偏移为 6, 总跨度为 7.
  - 先修 [layout.cpp](layout.cpp), [cosize.cpp](cosize.cpp)

- [ ] [cute::shape · 从布局取回形状](shape_of.cpp)
  - `cute::shape` 读取布局各轴的长度或指定子轴的形状, 不把步长算进长度.
  - 步长 (8,1) 不改变 (3,4) 的逻辑范围.
  - 先修 [make_layout.cpp](make_layout.cpp)

- [ ] [congruent · 比较轴的嵌套结构](congruent.cpp)
  - `congruent` 检查两个描述的树形结构是否相同, 不比较每个叶子的数值.
  - (3,4) 与步长 (8,1) 结构一致. (3,(2,2)) 和平坦的 (3,4) 不一致.
  - 先修 [make_shape.cpp](make_shape.cpp), [make_stride.cpp](make_stride.cpp)

- [ ] [ceil_div · 计算覆盖范围所需的块数](ceil_div.cpp)
  - `ceil_div` 对非负长度和正块长计算向上取整的商, 也可逐轴处理形状.
  - 长度 17 分成 8 个元素一块需要 3 块, 长度 16 恰好需要 2 块.
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [round_up · 补齐到指定倍数](round_up.cpp)
  - `round_up` 返回不小于给定长度的最小对齐倍数.
  - 17 向上对齐到 8 的倍数得到 24. 先求块数再乘块长得到相同结果.
  - 先修 [ceil_div.cpp](ceil_div.cpp)

- [ ] [append · 把缺少的轴补到指定数量](append.cpp)
  - `append` 模板参数给出目标轴数, 末尾用指定值填充.
  - 把二维形状补成三维时, 新增的批次长度为 1. 已有三个轴时不追加.
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [take · 截取连续的轴](take.cpp)
  - `take` 保留下标属于半开区间 [B,E) 的项, 不包含 E.
  - 对 (M,N,K) 取 [0,2) 得到 (M,N), 取 [1,3) 得到 (N,K).
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [LayoutRight · 末轴连续的紧凑布局](layout_right.cpp)
  - `LayoutRight` 为 make_layout 选择末轴连续的步长, 与 GenRowMajor 为同一类型.
  - 3×4 的坐标 (1,2) 对应偏移 6.
  - 先修 [gen_row_major.cpp](gen_row_major.cpp)

- [ ] [LayoutLeft · 首轴连续的紧凑布局](layout_left.cpp)
  - `LayoutLeft` 为 make_layout 选择首轴连续的步长, 与 GenColMajor 为同一类型.
  - 3×4 的坐标 (1,2) 对应偏移 7.
  - 先修 [gen_col_major.cpp](gen_col_major.cpp)

- [ ] [get_nonswizzle_portion · 取出重排之前的布局](get_nonswizzle_portion.cpp)
  - `get_nonswizzle_portion` 从带 Swizzle 的组合布局里取出底层坐标到偏移的映射. 普通布局原样返回.
  - 同一坐标在重排前后的偏移不同. 取出底层布局后, 对所有偏移恢复原有的计算结果.
  - 先修 [swizzle.cpp](swizzle.cpp)

- [ ] [coalesce · 合并可线性表达的相邻模式](coalesce.cpp)
  - `coalesce` 简化布局层次, 保持按逻辑线性索引访问时的偏移.
  - 紧凑的 4×2 视图合成一轴. 第二轴带填充时保留两轴, 每个逻辑索引仍映射到原地址.
  - 先修 [make_layout.cpp](make_layout.cpp), [rank.cpp](rank.cpp), [size.cpp](size.cpp), [make_stride.cpp](make_stride.cpp)

- [ ] [make_identity_layout · 保留多维坐标本身](identity_layout.cpp)
  - `make_identity_layout` 用基向量创建坐标到坐标的映射. 每个轴的输出保留其原来的坐标.
  - 二维布局返回 (M,N) 坐标, 用同一输入对照紧凑布局给出的线性编号.
  - 先修 [make_layout.cpp](make_layout.cpp), [get.cpp](get.cpp)

- [ ] [right_inverse · 反求紧凑偏移对应的输入编号](right_inverse.cpp)
  - `right_inverse` 为原布局可连续覆盖的偏移段构造右逆, 使 layout(inverse(i)) 等于 i.
  - 紧凑行主布局对所有偏移可逆. 行间存在填充时, 右逆只覆盖起始的连续段.
  - 先修 [make_stride.cpp](make_stride.cpp), [size.cpp](size.cpp), [coalesce.cpp](coalesce.cpp)

- [ ] [conditional_return · 按布局条件选择不同返回类型](conditional_return.cpp)
  - `conditional_return` 用编译期布尔条件选择一个返回值, 允许两个分支拥有不同的类型.
  - 为零步长选择静态零, 为普通步长保留运行时整数. 核对选出的值与类型.
  - 先修 [int.cpp](int.cpp), [make_stride.cpp](make_stride.cpp)

- [ ] [get_flat_coord · 把存储偏移转换为逐轴坐标](get_flat_coord.cpp)
  - `get_flat_coord` 用布局的步长反算坐标，并把层次模式压到每个顶层轴的一个整数.
  - 嵌套轴与另一轴交错，按逻辑序号遍历并核对反算的两个顶层坐标.
  - 先修 [make_layout.cpp](make_layout.cpp), [get.cpp](get.cpp), [rank.cpp](rank.cpp)

- [ ] [flatten · 展开层次形状和布局](flatten.cpp)
  - `flatten` 按原有顺序移除 mode 内的元组层次. 展开布局时形状与步长同步展开.
  - 用三个展开后的轴核对原有的嵌套坐标, 并验证每点仍映射到原偏移.
  - 先修 [rank.cpp](rank.cpp), [make_layout.cpp](make_layout.cpp), [get.cpp](get.cpp)

- [ ] [make_tuple · 保留异构值的元组类型](make_tuple.cpp)
  - `make_tuple` 构造 CuTe 异构元组. 静态整数保留其类型, 运行期整数保留值.
  - 读取由静态常量、普通整数和嵌套元组构成的三个位置.
  - 先修 [get.cpp](get.cpp)

- [ ] [cute::tuple_element_t · 按索引提取形状元素的类型](tuple_element_t.cpp)
  - `cute::tuple_element_t` 取得元组或形状中指定位置的类型
  - 读取 tile 的首轴和末轴类型。对嵌套的序列轴再取一层，区分静态整数和运行期整数。
  - 核对公开 tuple_element<I,T>::type 与简写 tuple_element_t<I,T> 的类型等价。
  - 先修 [make_shape.cpp](make_shape.cpp), [make_tuple.cpp](make_tuple.cpp), [int.cpp](int.cpp)

- [ ] [cute::tuple_size · 读取元组类型的顶层元素个数](tuple_size.cpp)
  - `cute::tuple_size` 读取元组类型的顶层元素个数
  - 检查嵌套 Shape 的顶层元素数，核对 ::value 与整型常量对象的转换结果。
  - 先修 [make_shape.cpp](make_shape.cpp), [int.cpp](int.cpp)

- [ ] [cute::tuple_size_v · 把元组元素个数用作编译期整数](tuple_size_v.cpp)
  - `cute::tuple_size_v` 把元组元素个数用作编译期整数
  - 用四个顶层元素验证可以在跳过前两个元素后构造长度为二的数组。嵌套元素只占一个位置。
  - 先修 [tuple_size.cpp](tuple_size.cpp), [make_tuple.cpp](make_tuple.cpp), [int.cpp](int.cpp)

- [ ] [cute::is_valid · 探测某个表达式能否实例化](is_valid.cpp)
  - `cute::is_valid` 返回编译期布尔结果. 可以先创建可复用的探测器, 也可以同时传入被探测参数.
  - 检测有无 stride 成员的两个类型, 并核对单次调用与探测器结果一致.
  - 先修 无

- [ ] [filter_zeros · 压缩零步长广播轴](filter_zeros.cpp)
  - `filter_zeros` 把零步长轴的长度改为一, 保留层次与其它轴的步长.
  - 对照原布局中的三倍广播, 核对去除重复坐标后的编号.
  - 先修 [make_layout.cpp](make_layout.cpp), [make_stride.cpp](make_stride.cpp), [shape_of.cpp](shape_of.cpp), [size.cpp](size.cpp)

- [ ] [cute::Underscore · 切片时保留一个维度](underscore.cpp)
  - `cute::Underscore` 用 Underscore 类型占位，表示保留整个坐标轴。
  - 对 2×3 布局选择不同的固定坐标，依次保留长度为 2 和 3 的轴。
  - 先修 [make_layout.cpp](make_layout.cpp), [make_shape.cpp](make_shape.cpp), [size.cpp](size.cpp)

- [ ] [cute::slice · 用局部坐标选出布局中的保留轴](slice.cpp)
  - `cute::slice` 用局部坐标选出布局中的保留轴
  - 核对平面和嵌套布局的切片。保留轴沿用原步长，固定坐标带来的起点偏移由调用方单独处理。
  - 先修 [underscore.cpp](underscore.cpp), [make_tuple.cpp](make_tuple.cpp), [make_stride.cpp](make_stride.cpp), [int.cpp](int.cpp)

- [ ] [cute::product · 计算嵌套形状的总元素数](product.cpp)
  - `cute::product` 递归相乘整数元组的叶子。静态输入保持编译期结果。
  - 用嵌套 tile 核对元素总数能否被参与线程数整除，再用动态轴验证结果。
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [idx2crd · 把线性索引分解成坐标](idx2crd.cpp)
  - `idx2crd` 在紧凑形状中还原坐标。默认首轴变化最快，也支持显式紧凑步长。
  - 同一索引 13 在 4 × 8 形状的两种紧凑步长下还原为 (1, 3) 和 (1, 5)。
  - 先修 [make_shape.cpp](make_shape.cpp), [make_stride.cpp](make_stride.cpp)

- [ ] [repeat_like · 保持嵌套结构并替换叶子](repeat_like.cpp)
  - `repeat_like` 沿给定整数元组的结构，把每个叶子替换成同一个指定值。
  - 保持 ((2, 3), 4) 的层级，并把所有叶子设为静态 1，得到可作为布局占位的 ((1, 1), 1)。
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [cute::replace · 替换形状或步长的一个轴](replace.cpp)
  - `cute::replace` 按编译期下标替换一个轴，保留其他轴的值和结构。
  - 替换第二轴的嵌套形状，核对两侧的静态轴保持原值。
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [cute::is_constant · 区分静态整数与运行时值](is_constant.cpp)
  - `cute::is_constant` 判断类型是否携带指定的编译期整数，接收引用和 const 修饰。
  - 运行时整数与静态 _1 数值相同，只有静态类型符合谓词。
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [cute::find_if · 寻找第一个符合静态谓词的轴](find_if.cpp)
  - `cute::find_if` 按顺序评估谓词的编译期真值，返回首个匹配的静态下标。
  - 在步长 (1, 0, 8) 中定位首个既非 0 也非 1 的步长，再验证全部不匹配时返回元组长度。
  - 先修 [make_stride.cpp](make_stride.cpp), [is_constant.cpp](is_constant.cpp)

- [ ] [cute::evenly_divides · 检查完整 tile 是否恰好铺满](evenly_divides.cpp)
  - `cute::evenly_divides` 检查形状的各轴能否按给定 tile 形状整除。
  - 相同的 4 × 3 tile 可恰好覆盖 8 × 12，遇到 8 × 10 时有尾块。
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [cute::shape_div · 按轴除形状或折叠除数](shape_div.cpp)
  - `cute::shape_div` 元组除元组时对应轴递归相除。元组除标量时将除数依次分配给各轴。
  - 核对 (8, 12) 除以 (2, 3) 得到 (4, 4)，除以 4 得到 (2, 12)。
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [cute::product_each · 把嵌套形状每个顶层轴压成长度](product_each.cpp)
  - `cute::product_each` 分别求每个顶层轴的叶子乘积，保留顶层轴数。
  - 把 ((2, 3), (4, 5)) 的两个顶层轴转换成 (6, 20)。
  - 先修 [product.cpp](product.cpp)

- [ ] [as_arithmetic_tuple · 使坐标可以逐分量相加](as_arithmetic_tuple.cpp)
  - `as_arithmetic_tuple` 保留整数元组的层级，将每层转换为支持坐标算术的元组。
  - 将全零偏移与嵌套坐标相加，再叠加一组位移，验证每个轴保留对应关系。
  - 先修 [make_shape.cpp](make_shape.cpp), [repeat_like.cpp](repeat_like.cpp), [get.cpp](get.cpp)

- [ ] [make_coord_iterator · 从指定坐标迭代 tile](make_coord_iterator.cpp)
  - `make_coord_iterator` 从零坐标或给定起点在形状中前进。默认首轴变化最快。
  - 从 2 × 3 形状的 (1, 0) 开始，下一次迭代转到 (0, 1)，再前进一步到 (1, 1)。
  - 先修 [make_shape.cpp](make_shape.cpp), [get.cpp](get.cpp)

- [ ] [cute::safe_div · 在整除条件下调整访问步长](safe_div.cpp)
  - `cute::safe_div` 用整除前提进行整数除法。静态除法保留编译期值。
  - 把 8 个窄元素的步长换成每组 4 个元素的步长，分别验证静态和动态输入。
  - 先修 [make_shape.cpp](make_shape.cpp)

- [ ] [transform_layout · 逐模式生成布局](transform_layout.cpp)
  - `transform_layout` 对各顶层模式调用函数, 并按顺序组合返回的子布局. 双参数重载直接保留额外的模式.
  - 分别从各轴长度生成步长为 2 的模式, 以及把两个布局逐轴配对并保留未配对的末轴.
  - 先修 [make_layout.cpp](make_layout.cpp), [get.cpp](get.cpp), [rank.cpp](rank.cpp), [size.cpp](size.cpp), [stride.cpp](stride.cpp)

- [ ] [ComposedLayout · 保留含偏移的两层映射](composed_layout.cpp)
  - `ComposedLayout` 显式保存外层映射、偏移和内层布局. 坐标经内层映射后加偏移, 再交给外层.
  - 验证非零偏移进入外层之前的求值顺序, 并核对逻辑形状来自内层.
  - 先修 [composition.cpp](composition.cpp), [make_layout.cpp](make_layout.cpp), [rank.cpp](rank.cpp), [size.cpp](size.cpp)

- [ ] [layout_a · 从复合布局取出外层映射](composed_layout_a.cpp)
  - `layout_a` 返回 ComposedLayout 保存的外层布局, 可独立用于类型推导或坐标映射.
  - 比较单独的外层映射与完整复合映射的结果.
  - 先修 [composed_layout.cpp](composed_layout.cpp)

- [ ] [layout_b · 从复合布局取出内层映射](composed_layout_b.cpp)
  - `layout_b` 返回 ComposedLayout 保存的内层布局, 可独立用于类型推导或坐标映射.
  - 比较单独的内层映射与完整复合映射的结果.
  - 先修 [composed_layout.cpp](composed_layout.cpp)

- [ ] [is_static_v · 区分布局中的静态和动态参数](is_static_v.cpp)
  - `is_static_v` 测试类型是否继承 CuTe 的静态表示规则. 数值相同的运行期整数仍是动态参数.
  - 相同形状、不同步长类型得到不同结果, 用 if constexpr 选择静态路径.
  - 先修 [make_layout.cpp](make_layout.cpp)

- [ ] [is_tuple · 识别支持元组协议的类型](is_tuple.cpp)
  - `is_tuple` 编译期检测参数类型是否具有元组结构, 可区分单个整数和装有整数的元组.
  - 无元素和单元素元组均成立, 编译期整数和运行期整数均不成立.
  - 先修 [make_tuple.cpp](make_tuple.cpp)

- [ ] [cute::group · 把相邻布局模式收进一个坐标](group.cpp)
  - `cute::group` 将半开区间 [B,E) 的模式组合成一个顶层模式, 同时保留对应形状和步长.
  - 把原布局头两轴合成嵌套坐标, 核对 rank 变化与相同物理地址.
  - 先修 [make_layout.cpp](make_layout.cpp), [rank.cpp](rank.cpp), [make_tuple.cpp](make_tuple.cpp)

- [ ] [upcast · 把布局转换为宽元素单位](upcast.cpp)
  - `upcast` 按元素宽度比调整布局, 压缩连续轴并以新元素字节宽度表示其他轴的步长.
  - 连续轴的长度除以 2, 跨行步长按新单位除以 2, 广播步长保持 0.
  - 先修 [make_layout.cpp](make_layout.cpp), [size.cpp](size.cpp), [stride.cpp](stride.cpp)

- [ ] [is_layout · 判断类型是否为 CuTe 布局](is_layout.cpp)
  - `is_layout` 通过类型特征识别普通 Layout 和 ComposedLayout, 用于选择按布局或按元组解释的分支.
  - 用数值相同的形状和布局比较类型判断, 并核对复合布局和顶层 const 对结果的影响.
  - 先修 [composed_layout.cpp](composed_layout.cpp), [make_shape.cpp](make_shape.cpp)

- [ ] [rank_v · 从类型读取顶层模式数](rank_v.cpp)
  - `rank_v` 以编译期变量模板返回形状、步长或布局的顶层 rank.
  - 两层嵌套形状在顶层只有两个模式, 动态轴长度不影响 rank.
  - 先修 [make_layout.cpp](make_layout.cpp)

- [ ] [size_v · 从静态类型取得元素总数](size_v.cpp)
  - `size_v` 把静态形状或布局的逻辑大小作为编译期变量模板公开.
  - 用嵌套形状验证三个叶子维度连乘, 用带空隙布局验证大小仍按逻辑元素计数.
  - 先修 [make_layout.cpp](make_layout.cpp)

- [ ] [prepend · 在前端拼入或填充模式](prepend.cpp)
  - `prepend` 在元组前端拼入值或填充到指定 rank. 布局重载同步处理形状和步长.
  - 核对元组尾部顺序, 再验证布局前端填充同时保留各模式的形状和步长.
  - 先修 [make_tuple.cpp](make_tuple.cpp), [get.cpp](get.cpp), [make_layout.cpp](make_layout.cpp)

- [ ] [reverse · 反转顶层模式的顺序](reverse.cpp)
  - `reverse` 重排元组的顶层元素, 每项所含的子模式保持原有结构和顺序.
  - 反转包含嵌套模式和普通模式的元组, 比较前后深层值.
  - 先修 [make_tuple.cpp](make_tuple.cpp), [get.cpp](get.cpp)

- [ ] [transform_leaf · 变换元组叶子并保留层次](transform_leaf.cpp)
  - `transform_leaf` 递归遍历元组并对每个叶子调用同一个函数, 保留输入的嵌套结构.
  - 给所有叶子加一, 验证两个层次上的路径保持一致.
  - 先修 [make_tuple.cpp](make_tuple.cpp), [get.cpp](get.cpp)

- [ ] [make_arithmetic_tuple · 直接构造支持逐轴运算的坐标](make_arithmetic_tuple.cpp)
  - `make_arithmetic_tuple` 从各个坐标值构造 ArithmeticTuple, 支持编译期和运行期值的逐轴加减.
  - 使用静态整数与运行期整数构造两个坐标, 检查相加后各轴的实际值.
  - 先修 [as_arithmetic_tuple.cpp](as_arithmetic_tuple.cpp), [get.cpp](get.cpp)

- [ ] [is_scaled_basis · 识别带坐标基底的步长](is_scaled_basis.cpp)
  - `is_scaled_basis` 判断类型能否按带坐标基底的步长处理. 恒等布局的轴步长携带坐标轴信息.
  - 核对恒等布局的第一轴步长和普通线性布局的第一轴步长拥有不同类型标记.
  - 先修 [identity_layout.cpp](identity_layout.cpp), [stride.cpp](stride.cpp)

- [ ] [repeat · 构造若干相同元素](repeat.cpp)
  - `repeat` 构造若干相同元素
  - 传入一个值并在编译期指定数量. 验证三份值与长度为零的结果.
  - 先修 [make_tuple.cpp](make_tuple.cpp)

- [ ] [remove · 按索引移除一项](remove.cpp)
  - `remove` 按索引移除一项
  - 移除第二项, 校验幸存元素的顺序和类型.
  - 先修 [make_tuple.cpp](make_tuple.cpp)

- [ ] [filter_tuple · 根据返回的子元组保留或扩展元素](filter_tuple.cpp)
  - `filter_tuple` 根据返回的子元组保留或扩展元素
  - 逐元素映射为零个或多个元素并拼接. 一个负值被过滤, 一个正值扩展为两项.
  - 先修 [make_tuple.cpp](make_tuple.cpp)

- [ ] [cute::array · 固定长度容器也支持零元素模式](array.cpp)
  - `cute::array` 固定长度容器也支持零元素模式
  - 读取普通 CuTe 数组的元素和长度。零长度数组可参与模板实例化，begin 和 end 相等。
  - 先修 无

- [ ] [make_layout_like · 保留原访问顺序并压紧布局](make_layout_like.cpp)
  - `make_layout_like` 保留原访问顺序并压紧布局
  - 原布局的列步长为 4 且存在空洞。新布局保持第一轴最快变化，并把第二轴的步长收紧为 2。
  - 先修 [shape.cpp](shape.cpp), [stride_type.cpp](stride_type.cpp), [make_layout.cpp](make_layout.cpp)

- [ ] [unflatten · 恢复扁平布局的分层模式](unflatten.cpp)
  - `unflatten` 恢复扁平布局的分层模式
  - 用形状模板把三个扁平模式括成两层，逐一比较线性偏移。
  - 先修 [shape.cpp](shape.cpp), [stride_type.cpp](stride_type.cpp), [make_layout.cpp](make_layout.cpp), [rank.cpp](rank.cpp)

- [ ] [compact_col_major · 计算连续列优先步长](compact_col_major.cpp)
  - `compact_col_major` 计算连续列优先步长
  - 将 2×3 的形状映射为连续步长 (1,2)，逐轴比较。
  - 先修 [shape.cpp](shape.cpp), [get.cpp](get.cpp)

- [ ] [compact_row_major · 计算连续行优先步长](compact_row_major.cpp)
  - `compact_row_major` 计算连续行优先步长
  - 将 2×3 的形状映射为连续步长 (3,1)，逐轴比较。
  - 先修 [shape.cpp](shape.cpp), [get.cpp](get.cpp)

- [ ] [with_shape · 按线性坐标重新解释布局](with_shape.cpp)
  - `with_shape` 按线性坐标重新解释布局
  - 把长度 6、步长 2 的布局重解释为 2×3。新 shape 的线性坐标 i 对应相同偏移 2i。
  - 先修 [shape.cpp](shape.cpp), [make_layout.cpp](make_layout.cpp), [rank.cpp](rank.cpp)

- [ ] [get_hier_coord · 从紧凑布局的偏移反算分层坐标](get_hier_coord.cpp)
  - `get_hier_coord` 从紧凑布局的偏移反算分层坐标
  - 输入连续偏移 17，恢复分层坐标 ((1,2),2)，并用原布局映射回 17。
  - 先修 [shape.cpp](shape.cpp), [stride_type.cpp](stride_type.cpp), [get.cpp](get.cpp), [make_layout.cpp](make_layout.cpp)

- [ ] [left_inverse · 在布局像集上恢复逻辑坐标](left_inverse.cpp)
  - `left_inverse` 在布局像集上恢复逻辑坐标
  - 验证含空洞的静态布局满足 inverse(layout(i)) 等于 i。只遍历实际能产生的物理偏移。
  - 先修 [shape.cpp](shape.cpp), [stride_type.cpp](stride_type.cpp), [make_layout.cpp](make_layout.cpp)

- [ ] [logical_product · 将基础布局按互补偏移复制到多个块](logical_product.cpp)
  - `logical_product` 将基础布局按互补偏移复制到多个块
  - 两个块里的元素都保持步长 2。互补偏移 1 填入第一个块留下的空位。
  - 先修 [make_layout.cpp](make_layout.cpp)

- [ ] [flat_product · 把块内模式与块间模式展开到同一层](flat_product.cpp)
  - `flat_product` 把块内模式与块间模式展开到同一层
  - 按两个轴复制 2×2 的块，验证结果有四个顶层模式，每个顶层模式分别表示块内或块间坐标。
  - 先修 [shape.cpp](shape.cpp), [make_layout.cpp](make_layout.cpp), [rank.cpp](rank.cpp), [size.cpp](size.cpp)

- [ ] [blocked_product · 按轴保留块内与块间坐标的层次](blocked_product.cpp)
  - `blocked_product` 按轴保留块内与块间坐标的层次
  - 重复 2×2 的块，结果仍为两个顶层轴。每个轴同时含块内和块索引，验证一处非零坐标。
  - 先修 [shape.cpp](shape.cpp), [make_layout.cpp](make_layout.cpp), [make_tuple.cpp](make_tuple.cpp), [rank.cpp](rank.cpp), [size.cpp](size.cpp)

- [ ] [max_common_vector · 计算两个布局共同支持的连续向量长度](max_common_vector.cpp)
  - `max_common_vector` 计算两个布局共同支持的连续向量长度
  - 同一个列优先布局可共同连续访问 4 个元素，改为另一布局沿第二轴连续后，只剩 1 个。
  - 先修 [shape.cpp](shape.cpp), [stride_type.cpp](stride_type.cpp), [make_layout.cpp](make_layout.cpp)

- [ ] [recast_layout · 按新元素宽度重解释布局](recast_layout.cpp)
  - `recast_layout` 按新元素宽度重解释布局
  - 把每行 8 个 16 位元素重解释成 4 个 32 位元素。检查 shape 减半、行步长减半，字节位置保持一致。
  - 先修 [shape.cpp](shape.cpp), [stride_type.cpp](stride_type.cpp), [make_layout.cpp](make_layout.cpp), [size.cpp](size.cpp)

- [ ] [get_swizzle_portion · 区分组合布局的 Swizzle 和恒等重排](get_swizzle_portion.cpp)
  - `get_swizzle_portion` 区分组合布局的 Swizzle 和恒等重排
  - 对元布局检查偏移 64 不变。对显式 Swizzle 布局检查提取的重排把偏移 64 变为 72。
  - 先修 [shape.cpp](shape.cpp), [swizzle.cpp](swizzle.cpp), [composition.cpp](composition.cpp), [make_layout.cpp](make_layout.cpp)

- [ ] [make_int_tuple · 从运行期数组补齐固定秩元组](make_int_tuple.cpp)
  - `make_int_tuple` 从运行期数组补齐固定秩元组
  - 源数组只提供 2 个元素，把结果扩展到秩 4，并验证后两个位置填默认值。
  - 先修 [get.cpp](get.cpp)

- [ ] [make_int_tuple_from · 只填充布局类型中的动态槽位](make_int_tuple_from.cpp)
  - `make_int_tuple_from` 只填充布局类型中的动态槽位
  - 以固定首 stride 1 的嵌套步长为模板。两个运行期参数按先深度后顺序填入，静态常量保留。
  - 先修 [stride_type.cpp](stride_type.cpp), [get.cpp](get.cpp)

- [ ] [make_basis_like · 为嵌套坐标的每个叶子构造单位基](make_basis_like.cpp)
  - `make_basis_like` 为嵌套坐标的每个叶子构造单位基
  - 验证不同轴的单位基可以分别写入坐标元组的第一组第二项和第二组第一项。
  - 先修 [shape.cpp](shape.cpp), [get.cpp](get.cpp)

- [ ] [is_congruent · 检查两个类型的嵌套形状是否一致](is_congruent.cpp)
  - `is_congruent` 检查两个类型的嵌套形状是否一致
  - 形状和 stride 的数值可以不同。只要元组各层结构一致，编译期检查就返回 true。
  - 先修 [shape.cpp](shape.cpp), [stride_type.cpp](stride_type.cpp)

- [ ] [is_tuple_v · 区分单个模式与 CuTe 元组](is_tuple_v.cpp)
  - `is_tuple_v` 区分单个模式与 CuTe 元组
  - 整数维度与只含这个维度的 rank-1 元组是两种类型，只有后者通过该判定。
  - 先修 [shape.cpp](shape.cpp)

- [ ] [make_inttuple_iter · 用坐标元组作为迭代器的元素](make_inttuple_iter.cpp)
  - `make_inttuple_iter` 用坐标元组作为迭代器的元素
  - 迭代器起点保存坐标 (3,5)，索引 (2,4) 按轴相加并返回 (5,9)。
  - 先修 [get.cpp](get.cpp), [make_arithmetic_tuple.cpp](make_arithmetic_tuple.cpp)

- [ ] [ScaledBasis · 把标量附到分层坐标指定的叶子位置](scaled_basis.cpp)
  - `ScaledBasis` 把标量附到分层坐标指定的叶子位置
  - 将值 7 挂到坐标层级 (1,0)，转换为 ArithmeticTuple，并检查相邻叶子的零与目标值。
  - 先修 [as_arithmetic_tuple.cpp](as_arithmetic_tuple.cpp), [get.cpp](get.cpp)

- [ ] [cute::index_sequence · 用类型携带编译期下标包](index_sequence.cpp)
  - `cute::index_sequence` 用类型携带编译期下标包
  - 在不需要运行期数组的情况下区分不同的下标包，并检查相同下标产生同一类型。
  - 先修 无

- [ ] [cute::make_index_sequence · 生成从零到上界之前的编译期下标](make_index_sequence.cpp)
  - `cute::make_index_sequence` 生成从零到上界之前的编译期下标
  - 对 N=4 验证类型包含 0、1、2、3，供模板参数包展开使用。
  - 先修 [index_sequence.cpp](index_sequence.cpp)

- [ ] [cute::remove_cvref_t · 移除顶层 const 和引用以复用张量元素类型](cute_remove_cvref.cpp)
  - `cute::remove_cvref_t` 移除顶层 const 和引用以复用张量元素类型
  - 从 const int 引用提取 int。指针的底层 const 保留，因为它不属于被去除的顶层修饰。
  - 先修 无

- [ ] [cute::is_integral · 同时识别运行期整数与静态整数](cute_is_integral.cpp)
  - `cute::is_integral` 识别 CuTe 坐标运算可以使用的整数类型
  - 普通 int 与编译期常量都满足 CuTe 的整数判定。标准整型 trait 只识别前者。
  - 先修 无
