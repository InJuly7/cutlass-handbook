# 张量, 坐标与切片

先区分拥有存储的张量和借用指针的视图. 再观察切片, 分块如何保留原来的坐标.

- [ ] [make_tensor - 视图, 自有存储和别名](make_tensor.cu)
  - `make_tensor` 用指针和布局创建借用原存储的视图, 用显式元素类型和静态形状可以创建自有存储
  - 指针加布局创建视图. 写 view(1,2) 会修改 data[5]. 显式给出类型可另建独立存储.
  - 同一个指针配两种布局, a(1,2) 和 b(2,1) 指向同一元素.
  - 还可以直接传入指针, 形状和步长. 行步长来自运行时整数, 列步长固定为 1.
  - 先修 [gen_row_major.cu](../layout/gen_row_major.cu), [gen_col_major.cu](../layout/gen_col_major.cu)

- [ ] [Tensor - 由构造结果推导张量类型](tensor.cu)
  - `Tensor` 将存储引擎与布局组合为张量类型. 用已有视图初始化时可推导模板参数.
  - 用 Tensor 接收 make_tensor 的结果. 拷贝这种指针视图仍指向同一数组.
  - 先修 [make_tensor.cu](make_tensor.cu)

- [ ] [value_type - 从张量类型取得元素类型](value_type.cu)
  - `value_type` 张量的嵌套类型, 用于在泛型代码中声明一个元素值.
  - 指向 float 数组的视图以 float 作为元素值类型.
  - 先修 [tensor.cu](tensor.cu)

- [ ] [make_coord - 用一组下标定位元素](make_coord.cu)
  - `make_coord` 把各轴索引组合成一个坐标
  - 把 (1,2) 作为整体传入和分开传入, 定位到同一个元素.
  - 先修 [make_tensor.cu](make_tensor.cu)

- [ ] [_ - 切片时保留一轴](underscore.cu)
  - `_` 作为切片占位符时保留该轴, 其余轴按给定索引固定
  - 固定第 1 行后还剩 4 个元素, 修改切片会写回原张量.
  - 先修 [make_tensor.cu](make_tensor.cu), [size.cu](../layout/size.cu)

- [ ] [data - 取得切片的存储起点](data.cu)
  - `data` 对指针视图返回当前起点的迭代器, 不复制数据, 也不包含原视图的步长信息.
  - 切出第 1 行后起点前移 4 格. 以同一起点创建短视图, 写入仍落在原数组.
  - 先修 [underscore.cu](underscore.cu), [gen_row_major.cu](../layout/gen_row_major.cu)

- [ ] [make_identity_tensor - 用坐标追踪元素](make_identity_tensor.cu)
  - `make_identity_tensor` 创建按坐标返回坐标本身的张量, 无需存放一张坐标表
  - 切片后的下标 2 对应原坐标 (1,2). 可让坐标张量与数据经历同样的分块来检查边界.
  - 先修 [make_coord.cu](make_coord.cu), [underscore.cu](underscore.cu), [get.cu](../layout/get.cu)

- [ ] [tiled_divide - 块内位置与块编号](tiled_divide.cu)
  - `tiled_divide` 把张量切成重复的小块, 首个模式表示块内坐标, 后续模式选择块
  - 长度 8 按 4 拆成两块. 第 1 号块的局部下标 0 对应原下标 4.
  - 先修 [make_identity_tensor.cu](make_identity_tensor.cu), [logical_divide.cu](../layout/logical_divide.cu)

- [ ] [make_tile - 组合各轴分块描述](make_tile.cu)
  - `make_tile` 把各轴的分块描述组合在一起. 此处两个整数分别是块的行数和列数.
  - (2,4) 描述一个 2 行 4 列的块. 这里只构造描述, 不切分数据.
  - 先修 [get.cu](../layout/get.cu)

- [ ] [cute::Tile - 显式写出分块类型](tile.cpp)
  - `cute::Tile` 将每个轴的分块描述保存为元组类型, 与 make_tile 的推导结果对应.
  - 类型中的轴顺序为 16, 8, 16. 这里只描述分块, 没有划分张量.
  - 先修 [make_tile.cu](make_tile.cu)

- [ ] [local_tile - 按块坐标选取元素](local_tile.cu)
  - `local_tile` 按块形状和块坐标取局部视图, 未固定的块坐标成为保留轴
  - 对 4x8 的坐标张量取 2x4 的块, 行块固定为 1. 两个列块交界处的原坐标分别为 (2,3) 和 (2,4).
  - 两个块坐标都指定时, 结果仅保留块内的两个轴. 块号 (1,1) 的左上角是 (2,4).
  - 先修 [tiled_divide.cu](tiled_divide.cu), [make_tile.cu](make_tile.cu), [rank.cu](../layout/rank.cu)

- [ ] [group_modes - 把相邻轴合成一个可索引的轴](group_modes.cu)
  - `group_modes` 用半开区间 [B,E) 指定要合并的轴. 返回共享存储的分层视图, 不改变元素位置.
  - group_modes<1,3> 把 (2,3,4) 变成 (2,(3,4)). 合并轴长度 12, 下标 j + 3*k 对应原来的 (j,k).
  - 先修 [make_tensor.cu](make_tensor.cu), [size.cu](../layout/size.cu), [rank.cu](../layout/rank.cu)

- [ ] [select - 提取指定的轴](select.cu)
  - `select` 从元组按下标抽取指定轴
  - 在 (4,6,8) 中选第 0 和第 2 轴得到 (4,8), 交换次序得到 (8,4).
  - 先修 [make_shape.cu](../layout/make_shape.cu)

- [ ] [Step - 分块时忽略一个轴](step.cu)
  - `Step` 用 X 略去不参与当前视图的轴, 让不同张量复用同一分块坐标
  - select<0,2> 从 (4,6,8) 取出 (4,8). Step 中间的 X 忽略第 1 轴, 仅改变这个轴的块号不会改变视图.
  - 先修 [select.cu](select.cu), [local_tile.cu](local_tile.cu)

- [ ] [local_partition - 按线程编号选取元素](local_partition.cu)
  - `local_partition` 根据线程布局和线程编号取出该线程负责的元素视图
  - 两个线程交替取值. 编号 0 得到 0,2,4,6, 编号 1 得到 1,3,5,7. 划分不搬运数据.
  - 投影 Step<_1,X> 将二维线程网格的列轴忽略. 同一行的线程取得相同的一维视图.
  - 先修 [make_identity_tensor.cu](make_identity_tensor.cu), [step.cu](step.cu)

- [ ] [uint128_t - 128 位访问单位](uint128.cpp)
  - `uint128_t` 提供 128 位无符号整数类型, 可以表示一组连续数据的访问宽度
  - 一个 128 位整数占 16 字节.
  - 先修 无

- [ ] [recast - 改变访问单位](recast.cu)
  - `recast` 用新的元素类型解释同一段存储, 相应调整连续轴长度和步长
  - recast 沿连续轴把 8 个 half 合成一个访问单位
  - local_partition 在新单位上分工, 不能继续用原元素数作边界
  - 先修 [local_partition.cu](local_partition.cu), [half_t.cu](../../cutlass/numeric/half_t.cu), [uint128.cpp](uint128.cpp), [data.cu](data.cu)

- [ ] [make_gmem_ptr - 全局内存指针标签](make_gmem_ptr.cu)
  - `make_gmem_ptr` 标记全局内存指针
  - 每个线程包装全局内存中的一个地址并写入, 主机核对原始缓冲区的 32 个值. 包装只改变指针类型.
  - 先修 无

- [ ] [make_smem_ptr - 共享内存指针标签](make_smem_ptr.cu)
  - `make_smem_ptr` 标记共享内存指针
  - 每个线程包装共享内存地址并写入, warp 同步后读取相邻线程的数据. 包装只改变指针类型.
  - 先修 无

- [ ] [make_rmem_ptr - 普通指针的默认空间](make_rmem_ptr.cu)
  - `make_rmem_ptr` 标记寄存器空间指针
  - CuTe 把未标为全局或共享空间的普通指针视为寄存器空间指针. 再次标记会返回原指针.
  - 先修 无

- [ ] [flat_divide - 将块内轴和块号轴并列](flat_divide.cu)
  - `flat_divide` 将每个轴分为块内位置和块编号, 先列出所有块内轴, 再列出所有块号轴.
  - 4x6 按 2x3 分块得到 (2,3,2,2). 块号 (1,1) 内的 (1,2) 对应原坐标 (3,5).
  - 先修 [make_identity_tensor.cu](make_identity_tensor.cu), [make_tile.cu](make_tile.cu), [rank.cu](../layout/rank.cu)

- [ ] [array_aligned - 按布局和字节对齐分配存储](array_aligned.cu)
  - `array_aligned` 模板参数依次给出元素类型, 元素个数与字节对齐.
  - 7 个 float 需要 28 字节有效容量. 对齐到 16 字节后对象大小为 32 字节.
  - 先修 [cosize_v.cu](../layout/cosize_v.cu), [data.cu](data.cu)

- [ ] [lazy::transform - 按需生成坐标谓词](lazy_transform.cu)
  - `lazy::transform` 把函数应用到张量元素, 在访问结果时计算, 不预先分配结果张量.
  - 改变原张量元素后, 谓词视图读到的新结果随之变化.
  - 先修 [make_tensor.cu](make_tensor.cu), [size.cu](../layout/size.cu)

- [ ] [domain_offset - 从共享缓冲区切到某条序列的起点](domain_offset.cu)
  - `domain_offset` 从给定坐标移动张量视图的原点, 保留视图形状. 有效访问范围由调用者控制.
  - 原点移动到 (2, 0) 后, 用 local_tile 只访问剩余的两行. 读写仍作用在原来的存储.
  - 先修 [local_tile.cu](local_tile.cu), [data.cu](data.cu)

- [ ] [raw_pointer_cast - 从张量指针提取底层地址](raw_pointer_cast.cu)
  - `raw_pointer_cast` 解开带地址空间标记的 CuTe 指针, 返回相同位置的原始指针.
  - 张量切到第二行后取得其地址, 核对地址和切片位置相同.
  - 先修 [data.cu](data.cu), [make_gmem_ptr.cu](make_gmem_ptr.cu), [underscore.cu](underscore.cu)

- [ ] [aligned_struct - 为自定义缓冲区声明起始对齐](aligned_struct.cu)
  - `aligned_struct` 作为共享存储结构的基类, 提供要求的字节对齐.
  - 验证 16 和 128 字节对齐, 并检查结构数组的每个元素保持 128 字节对齐.
  - 先修 无

- [ ] [is_rmem - 核对寄存器张量的地址空间标签](is_rmem.cu)
  - `is_rmem` 通过指针或张量引擎的类型检查寄存器视图. 显式 GMEM 和 SMEM 标记会给出 false.
  - 用真实全局, 共享和线程私有地址构造三个张量, 编译期识别地址标签并用相同值验证三个视图.
  - 先修 [make_gmem_ptr.cu](make_gmem_ptr.cu), [make_smem_ptr.cu](make_smem_ptr.cu), [make_rmem_ptr.cu](make_rmem_ptr.cu), [make_tensor.cu](make_tensor.cu), [make_layout.cu](../layout/make_layout.cu)

- [ ] [uint_bit - 按逻辑位宽选无符号访问类型](uint_bit.cpp)
  - `uint_bit` 按指定位宽查找对应的整数类型, 使用 type 取得结果.
  - 核对 32 位访问和 128 位向量访问对应的类型.
  - 先修 [uint128.cpp](uint128.cpp)

- [ ] [uint_bit_t - 直接取得按位宽选出的类型](uint_bit_t.cpp)
  - `uint_bit_t` 按编译期位数返回对应的无符号标量或宽向量类型.
  - 将两个 8 字节元素所需的位宽换算为一个 128 位访问类型.
  - 先修 [uint_bit.cpp](uint_bit.cpp)

- [ ] [uint_byte_t - 按字节数选择向量访问类型](uint_byte_t.cpp)
  - `uint_byte_t` 以字节为单位查询无符号访问类型.
  - 用四个 4 字节元素组成一组, 核对查询返回 16 字节类型.
  - 先修 [uint_bit_t.cpp](uint_bit_t.cpp)

- [ ] [cute::Coord - 显式构造坐标类型](coord_type.cu)
  - `cute::Coord` 显式构造坐标类型
  - 编译期坐标轴可以混合动态坐标; 构造结果与 make_coord 一致.
  - 先修 [make_coord.cu](make_coord.cu), [get.cu](../layout/get.cu)

- [ ] [Tensor::layout - 取出张量的布局对象](tensor_layout.cu)
  - `Tensor::layout` 取出张量的布局对象
  - 从有填充的视图读取布局, 核对其坐标偏移和张量读取的元素.
  - 先修 [tensor.cu](tensor.cu), [make_layout.cu](../layout/make_layout.cu), [make_stride.cu](../layout/make_stride.cu), [get.cu](../layout/get.cu)

- [ ] [Tensor::shape - 返回视图的各轴形状](tensor_shape.cu)
  - `Tensor::shape` 返回视图的各轴形状.
  - 同一个带 padding 的视图, 成员返回逻辑形状.
  - 先修 [tensor_layout.cu](tensor_layout.cu), [get.cu](../layout/get.cu), [make_stride.cu](../layout/make_stride.cu), [size.cu](../layout/size.cu)

- [ ] [Tensor::size - 返回视图的逻辑元素数量](tensor_size.cu)
  - `Tensor::size` 返回视图的逻辑元素数量.
  - 2x3 张量的逻辑元素数是 6, 与行末 padding 无关.
  - 先修 [tensor_layout.cu](tensor_layout.cu), [get.cu](../layout/get.cu), [make_stride.cu](../layout/make_stride.cu), [size.cu](../layout/size.cu)

- [ ] [Tensor::stride - 返回视图的各轴步长](tensor_stride.cu)
  - `Tensor::stride` 返回视图的各轴步长.
  - 行步长为 4, 列步长为 1, 对应带 padding 的二维张量.
  - 先修 [tensor_layout.cu](tensor_layout.cu), [get.cu](../layout/get.cu), [make_stride.cu](../layout/make_stride.cu), [size.cu](../layout/size.cu)

- [ ] [cute::layout - 通过自由函数取得张量布局](layout_of.cu)
  - `cute::layout` 通过自由函数取得张量布局
  - 取得整体布局以及单个轴的布局, 核对同一坐标下的偏移.
  - 先修 [tensor_layout.cu](tensor_layout.cu), [make_layout.cu](../layout/make_layout.cu), [make_stride.cu](../layout/make_stride.cu)

- [ ] [make_ordered_layout - 指定各轴紧凑排列的优先级](make_ordered_layout.cu)
  - `make_ordered_layout` 顺序元组中 0 所在的轴最先变化, 后续轴依次乘上前面各轴的长度.
  - 对 (2,3,4) 使用顺序 (1,0,2), 第 1 轴连续, 步长为 (3,1,6).
  - 先修 [step.cu](step.cu), [stride.cu](../layout/stride.cu)

- [ ] [outer_partition - 固定块内坐标并取出各块对应的元素](outer_partition.cu)
  - `outer_partition` 固定块内坐标并取出各块对应的元素
  - 把 12 个槽位按 3 个元素分块, 再取每块内索引 1. 结果为 1, 4, 7, 10.
  - 4x4 张量按 2x2 切块, 固定每块内的 (1,0) 后, 取得四个块的同位置元素.
  - 先修 [make_layout.cu](../layout/make_layout.cu), [make_tensor.cu](make_tensor.cu), [make_coord.cu](make_coord.cu)

- [ ] [print_tensor - 按逻辑坐标查看数值](print_tensor.cu)
  - `print_tensor` 按张量的逻辑轴输出元素. 第二个参数为 false 时省略类型和布局信息.
  - 同一段连续内存按列主序解释, 首行应为 1,3,5, 次行为 2,4,6.
  - 先修 [make_tensor.cu](make_tensor.cu)

- [ ] [zipped_divide - 把块内坐标与块编号分成两个模式](zipped_divide.cu)
  - `zipped_divide` 将多个轴的块内坐标归到同一模式, 将块间编号归到第二个模式.
  - 将 4x6 视图按 2x3 切成四块. 用两个坐标元组逐项核对原始偏移.
  - Tensor 重载返回借用同一存储的分块视图, 修改第 (1,0) 块内 (1,2) 会写回源坐标 (3,2).
  - 先修 [logical_divide.cu](../layout/logical_divide.cu), [local_tile.cu](local_tile.cu), [rank.cu](../layout/rank.cu)

- [ ] [elem_less - 逐轴判断是否在边界内](elem_less.cu)
  - `elem_less` 对两个等结构的坐标逐项做严格小于比较, 每轴都要满足.
  - 对形状 (3,5), (2,4) 有效, (2,5) 和 (3,0) 越过边界.
  - 先修 [make_coord.cu](make_coord.cu), [make_shape.cu](../layout/make_shape.cu)

- [ ] [cute::filter - 消去广播和退化轴](filter.cu)
  - `cute::filter` 过滤零步长模式, 去掉长度为一的模式并合并相邻的连续模式. Tensor 重载保留同一底层存储.
  - 对比布局和张量重载, 核对有效偏移及视图写回.
  - 先修 [coalesce.cu](../layout/coalesce.cu), [make_tensor.cu](make_tensor.cu), [rank.cu](../layout/rank.cu), [size.cu](../layout/size.cu)

- [ ] [ArrayEngine - 查看张量的自有元素存储](array_engine.cu)
  - `ArrayEngine` 为固定数量的元素提供自有存储; 将其与布局组合成 Tensor.
  - 两个张量分别复制 ArrayEngine 的存储, 修改其中一个张量不会修改另一个.
  - 先修 [tensor.cu](tensor.cu), [make_layout.cu](../layout/make_layout.cu)

- [ ] [Layout::compose - 为布局应用新的索引映射](compose.cu)
  - `Layout::compose` 在现有布局上组合新的索引映射, 可以逐模式传入布局和通配符.
  - 内布局先把 3 映射为 6, 外布局再映射为 12.
  - 逐模式组合时第 0 轴隔项取值, 第 1 轴原样保留.
  - 先修 [composition.cu](../layout/composition.cu), [underscore.cu](underscore.cu)

- [ ] [ArrayEngine::begin - 取得自有存储的首地址](array_engine_begin.cu)
  - `ArrayEngine::begin` 返回 ArrayEngine 的元素迭代器, 可用于读写其存储.
  - 一个 warp 共用 ArrayEngine 的 32 项共享内存; 各 lane 经 begin 返回的地址写数据, 同步后读取相邻 lane 写入的值.
  - 先修 [array_engine.cu](array_engine.cu)

- [ ] [ViewEngine - 保存借用型迭代器](view_engine.cu)
  - `ViewEngine` 借用外部存储的引擎类型, 复制引擎只复制迭代器.
  - 两个 Tensor 由同一 ViewEngine 构造, 修改其中一个会写回原始数组和另一个视图.
  - 先修 [tensor.cu](tensor.cu), [make_layout.cu](../layout/make_layout.cu)

- [ ] [Tensor::engine - 取回张量存储引擎](tensor_engine.cu)
  - `Tensor::engine` 返回张量内部引擎的引用; 引擎负责持有或借用底层存储.
  - 指针视图返回 ViewEngine<int*>&, 自有张量返回 ArrayEngine<int,4>&, 因此都能直接访问内部引擎.
  - 先修 [view_engine.cu](view_engine.cu), [array_engine.cu](array_engine.cu)

- [ ] [Tensor::operator&#91;&#93; - 用中括号访问元素](tensor_subscript.cu)
  - `Tensor::operator[]` 按布局把坐标转换成元素地址, 并返回该元素的引用.
  - 行主序二维张量用线性逻辑编号 3 访问坐标 (1,1), 修改结果反映在底层数组.
  - 先修 [make_tensor.cu](make_tensor.cu)

- [ ] [ViewEngine::begin - 读取借用存储迭代器](view_engine_begin.cu)
  - `ViewEngine::begin` 返回借用型引擎内部保存的迭代器引用.
  - 通过 engine().begin() 取回原数组指针, 写入元素会修改张量视图.
  - 先修 [tensor_engine.cu](tensor_engine.cu)

- [ ] [ViewEngine::value_type - 借用引擎的元素类型](view_engine_value_type.cu)
  - `ViewEngine::value_type` 从引擎的迭代器类型提取元素值类型.
  - 借用 float 数组时, 引擎的 value_type 是 float, 即使引擎表达式本身是引用.
  - 先修 [tensor_engine.cu](tensor_engine.cu)

- [ ] [counting_iterator - 用整数序列代替实际数组](counting_iterator.cu)
  - `counting_iterator` 保存起始整数; 解引用和偏移计算产生整数值, 无需为每个位置分配数据.
  - 以 42 为起点的 (4,8) 张量, lane i 读取 42+i.
  - 先修 [make_tensor.cu](make_tensor.cu)

- [ ] [inner_partition - 固定块编号取块内视图](inner_partition.cu)
  - `inner_partition` 按 tiler 分块后固定块间坐标, 返回对应块内的张量视图.
  - 长度 12 按 3 分块, 取第 2 块得到索引 6, 7, 8; 写入视图会修改原数组.
  - 4x4 张量按 2x2 切块, 固定块编号 (1,0) 后取得 m=2,3, n=0,1 四项.
  - 先修 [make_tensor.cu](make_tensor.cu), [logical_divide.cu](../layout/logical_divide.cu), [make_coord.cu](make_coord.cu)
