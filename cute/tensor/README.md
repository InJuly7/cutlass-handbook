# 张量、坐标与切片

先区分拥有存储的张量和借用指针的视图. 再观察切片、分块如何保留原来的坐标.

- [ ] [make_tensor · 视图、自有存储和别名](make_tensor.cpp)
  - `make_tensor` 用指针和布局创建借用原存储的视图, 用显式元素类型和静态形状可以创建自有存储
  - 指针加布局创建视图. 写 view(1,2) 会修改 data[5]. 显式给出类型可另建独立存储.
  - 同一个指针配两种布局, a(1,2) 和 b(2,1) 指向同一元素.
  - 还可以直接传入指针、形状和步长. 行步长来自运行时整数, 列步长固定为 1.
  - 先修 [gen_row_major.cpp](../layout/gen_row_major.cpp), [gen_col_major.cpp](../layout/gen_col_major.cpp)

- [ ] [Tensor · 由构造结果推导张量类型](tensor.cpp)
  - `Tensor` 将存储引擎与布局组合为张量类型. 用已有视图初始化时可推导模板参数.
  - 用 Tensor 接收 make_tensor 的结果. 拷贝这种指针视图仍指向同一数组.
  - 先修 [make_tensor.cpp](make_tensor.cpp)

- [ ] [value_type · 从张量类型取得元素类型](value_type.cpp)
  - `value_type` 张量的嵌套类型, 用于在泛型代码中声明一个元素值.
  - 指向 float 数组的视图以 float 作为元素值类型.
  - 先修 [tensor.cpp](tensor.cpp)

- [ ] [make_coord · 用一组下标定位元素](make_coord.cpp)
  - `make_coord` 把各轴索引组合成一个坐标
  - 把 (1,2) 作为整体传入和分开传入, 定位到同一个元素.
  - 先修 [make_tensor.cpp](make_tensor.cpp)

- [ ] [_ · 切片时保留一轴](underscore.cpp)
  - `_` 作为切片占位符时保留该轴, 其余轴按给定索引固定
  - 固定第 1 行后还剩 4 个元素, 修改切片会写回原张量.
  - 先修 [make_tensor.cpp](make_tensor.cpp), [size.cpp](../layout/size.cpp)

- [ ] [data · 取得切片的存储起点](data.cpp)
  - `data` 对指针视图返回当前起点的迭代器, 不复制数据, 也不包含原视图的步长信息.
  - 切出第 1 行后起点前移 4 格. 以同一起点创建短视图, 写入仍落在原数组.
  - 先修 [underscore.cpp](underscore.cpp), [gen_row_major.cpp](../layout/gen_row_major.cpp)

- [ ] [make_identity_tensor · 用坐标追踪元素](make_identity_tensor.cpp)
  - `make_identity_tensor` 创建按坐标返回坐标本身的张量, 无需存放一张坐标表
  - 切片后的下标 2 对应原坐标 (1,2). 可让坐标张量与数据经历同样的分块来检查边界.
  - 先修 [make_coord.cpp](make_coord.cpp), [underscore.cpp](underscore.cpp), [get.cpp](../layout/get.cpp)

- [ ] [tiled_divide · 块内位置与块编号](tiled_divide.cpp)
  - `tiled_divide` 把张量切成重复的小块, 首个模式表示块内坐标, 后续模式选择块
  - 长度 8 按 4 拆成两块. 第 1 号块的局部下标 0 对应原下标 4.
  - 先修 [make_identity_tensor.cpp](make_identity_tensor.cpp), [logical_divide.cpp](../layout/logical_divide.cpp)

- [ ] [make_tile · 组合各轴分块描述](make_tile.cpp)
  - `make_tile` 把各轴的分块描述组合在一起. 此处两个整数分别是块的行数和列数.
  - (2,4) 描述一个 2 行 4 列的块. 这里只构造描述, 不切分数据.
  - 先修 [get.cpp](../layout/get.cpp)

- [ ] [cute::Tile · 显式写出分块类型](tile.cpp)
  - `cute::Tile` 将每个轴的分块描述保存为元组类型, 与 make_tile 的推导结果对应.
  - 类型中的轴顺序为 16, 8, 16. 这里只描述分块, 没有划分张量.
  - 先修 [make_tile.cpp](make_tile.cpp)

- [ ] [local_tile · 按块坐标选取元素](local_tile.cpp)
  - `local_tile` 按块形状和块坐标取局部视图, 未固定的块坐标成为保留轴
  - 对 4×8 的坐标张量取 2×4 的块, 行块固定为 1. 两个列块交界处的原坐标分别为 (2,3) 和 (2,4).
  - 两个块坐标都指定时, 结果仅保留块内的两个轴. 块号 (1,1) 的左上角是 (2,4).
  - 先修 [tiled_divide.cpp](tiled_divide.cpp), [make_tile.cpp](make_tile.cpp), [rank.cpp](../layout/rank.cpp)

- [ ] [group_modes · 把相邻轴合成一个可索引的轴](group_modes.cpp)
  - `group_modes` 用半开区间 [B,E) 指定要合并的轴. 返回共享存储的分层视图, 不改变元素位置.
  - group_modes<1,3> 把 (2,3,4) 变成 (2,(3,4)). 合并轴长度 12, 下标 j + 3*k 对应原来的 (j,k).
  - 先修 [make_tensor.cpp](make_tensor.cpp), [size.cpp](../layout/size.cpp), [rank.cpp](../layout/rank.cpp)

- [ ] [print_tensor · 按逻辑坐标查看数值](print_tensor.cpp)
  - `print_tensor` 按张量的逻辑轴输出元素. 第二个参数为 false 时省略类型和布局信息.
  - 同一段连续内存按列主序解释, 首行应为 1,3,5, 次行为 2,4,6.
  - 先修 [make_tensor.cpp](make_tensor.cpp)

- [ ] [select · 提取指定的轴](select.cpp)
  - `select` 从元组按下标抽取指定轴
  - 在 (4,6,8) 中选第 0 和第 2 轴得到 (4,8), 交换次序得到 (8,4).
  - 先修 [make_shape.cpp](../layout/make_shape.cpp)

- [ ] [Step · 分块时忽略一个轴](step.cpp)
  - `Step` 用 X 略去不参与当前视图的轴, 让不同张量复用同一分块坐标
  - select<0,2> 从 (4,6,8) 取出 (4,8). Step 中间的 X 忽略第 1 轴, 仅改变这个轴的块号不会改变视图.
  - 先修 [select.cpp](select.cpp), [local_tile.cpp](local_tile.cpp)

- [ ] [local_partition · 按线程编号选取元素](local_partition.cpp)
  - `local_partition` 根据线程布局和线程编号取出该线程负责的元素视图
  - 两个线程交替取值. 编号 0 得到 0,2,4,6, 编号 1 得到 1,3,5,7. 划分不搬运数据.
  - 投影 Step<_1,X> 将二维线程网格的列轴忽略. 同一行的线程取得相同的一维视图.
  - 先修 [make_identity_tensor.cpp](make_identity_tensor.cpp), [step.cpp](step.cpp)

- [ ] [uint128_t · 128 位访问单位](uint128.cpp)
  - `uint128_t` 提供 128 位无符号整数类型, 可以表示一组连续数据的访问宽度
  - 一个 128 位整数占 16 字节.
  - 先修 无

- [ ] [recast · 改变访问单位](recast.cpp)
  - `recast` 用新的元素类型解释同一段存储, 相应调整连续轴长度和步长
  - recast 沿连续轴把 8 个 half 合成一个访问单位
  - local_partition 在新单位上分工, 不能继续用原元素数作边界
  - 先修 [local_partition.cpp](local_partition.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp), [uint128.cpp](uint128.cpp), [data.cpp](data.cpp)

- [ ] [make_gmem_ptr · 全局内存指针标签](make_gmem_ptr.cpp)
  - `make_gmem_ptr` 标记全局内存指针
  - 包装指针不会分配或搬运数据. 此处只检查包装类型, 不解引用.
  - 先修 无

- [ ] [make_smem_ptr · 共享内存指针标签](make_smem_ptr.cpp)
  - `make_smem_ptr` 标记共享内存指针
  - 包装指针不会分配或搬运数据. 此处只检查包装类型, 不解引用.
  - 先修 无

- [ ] [make_rmem_ptr · 普通指针的默认空间](make_rmem_ptr.cpp)
  - `make_rmem_ptr` 标记寄存器空间指针
  - CuTe 把未标为全局或共享空间的普通指针视为寄存器空间指针. 再次标记会返回原指针.
  - 先修 无

- [ ] [make_ordered_layout · 指定各轴紧凑排列的优先级](make_ordered_layout.cpp)
  - `make_ordered_layout` 顺序元组中 0 所在的轴最先变化, 后续轴依次乘上前面各轴的长度.
  - 对 (2,3,4) 使用顺序 (1,0,2), 第 1 轴连续, 步长为 (3,1,6).
  - 先修 [step.cpp](step.cpp), [stride.cpp](../layout/stride.cpp)

- [ ] [flat_divide · 将块内轴和块号轴并列](flat_divide.cpp)
  - `flat_divide` 将每个轴分为块内位置和块编号, 先列出所有块内轴, 再列出所有块号轴.
  - 4×6 按 2×3 分块得到 (2,3,2,2). 块号 (1,1) 内的 (1,2) 对应原坐标 (3,5).
  - 先修 [make_identity_tensor.cpp](make_identity_tensor.cpp), [make_tile.cpp](make_tile.cpp), [rank.cpp](../layout/rank.cpp)

- [ ] [make_coord_tensor · 把布局输出当作张量元素](make_coord_tensor.cpp)
  - `make_coord_tensor` 按布局计算索引值, 无需分配元素数组. 普通线性布局返回偏移, 坐标布局可返回坐标.
  - 有空位的两行从 0 和 4 开始. 与坐标张量不同, 位置 (1,2) 返回标量 6.
  - 先修 [make_identity_tensor.cpp](make_identity_tensor.cpp), [make_layout.cpp](../layout/make_layout.cpp)

- [ ] [array_aligned · 按布局和字节对齐分配存储](array_aligned.cpp)
  - `array_aligned` 模板参数依次给出元素类型、元素个数与字节对齐.
  - 7 个 float 需要 28 字节有效容量. 对齐到 16 字节后对象大小为 32 字节.
  - 先修 [cosize_v.cpp](../layout/cosize_v.cpp), [data.cpp](data.cpp)

- [ ] [elem_less · 逐轴判断是否在边界内](elem_less.cpp)
  - `elem_less` 对两个等结构的坐标逐项做严格小于比较, 每轴都要满足.
  - 对形状 (3,5), (2,4) 有效, (2,5) 和 (3,0) 越过边界.
  - 先修 [make_coord.cpp](make_coord.cpp), [make_shape.cpp](../layout/make_shape.cpp)

- [ ] [lazy::transform · 按需生成坐标谓词](lazy_transform.cpp)
  - `lazy::transform` 把函数应用到张量元素, 在访问结果时计算, 不预先分配结果张量.
  - 改变原张量元素后, 谓词视图读到的新结果随之变化.
  - 先修 [make_tensor.cpp](make_tensor.cpp), [size.cpp](../layout/size.cpp)

- [ ] [ArrayEngine · 查看张量的自有元素存储](array_engine.cpp)
  - `ArrayEngine` 以固定容量保存元素, 用 begin 取得传给张量的迭代器.
  - 容器内 4 个 int 与张量视图共享存储. 写入 (1,1) 后底层偏移 3 发生变化.
  - 先修 [make_tensor.cpp](make_tensor.cpp)

- [ ] [domain_offset · 从共享缓冲区切到某条序列的起点](domain_offset.cpp)
  - `domain_offset` 从给定坐标移动张量视图的原点, 保留视图形状. 有效访问范围由调用者控制.
  - 原点移动到 (2, 0) 后, 用 local_tile 只访问剩余的两行. 读写仍作用在原来的存储.
  - 先修 [local_tile.cpp](local_tile.cpp), [data.cpp](data.cpp)

- [ ] [zipped_divide · 把块内坐标与块编号分成两个模式](zipped_divide.cpp)
  - `zipped_divide` 将多个轴的块内坐标归到同一模式, 将块间编号归到第二个模式.
  - 将 4×6 视图按 2×3 切成四块. 用两个坐标元组逐项核对原始偏移.
  - 先修 [logical_divide.cpp](../layout/logical_divide.cpp), [local_tile.cpp](local_tile.cpp), [rank.cpp](../layout/rank.cpp)

- [ ] [raw_pointer_cast · 从张量指针提取底层地址](raw_pointer_cast.cpp)
  - `raw_pointer_cast` 解开带地址空间标记的 CuTe 指针, 返回相同位置的原始指针.
  - 张量切到第二行后取得其地址, 核对地址和切片位置相同.
  - 先修 [data.cpp](data.cpp), [make_gmem_ptr.cpp](make_gmem_ptr.cpp), [underscore.cpp](underscore.cpp)

- [ ] [recast_ptr · 更换指针所解释的元素类型](recast_ptr.cpp)
  - `recast_ptr` 更换指针所解释的元素类型
  - 普通指针保留 const，亚字节目标获得按半字节步进的迭代器，GMEM 和 SMEM 包装保留地址空间类型。
  - 先修 [uint4.cpp](../../cutlass/numeric/uint4.cpp), [make_gmem_ptr.cpp](make_gmem_ptr.cpp), [make_smem_ptr.cpp](make_smem_ptr.cpp), [raw_pointer_cast.cpp](raw_pointer_cast.cpp)

- [ ] [make_tmem_ptr · 用字地址构造 TMEM 指针](make_tmem_ptr.cpp)
  - `make_tmem_ptr` 把 TMEM 的整数地址解释为指定元素类型的指针. 指针偏移按元素位宽换算成 TMEM 字地址.
  - 同一起始地址上, 4 个 float 和 8 个 half 的偏移都为 4 个 TMEM 字.
  - 先修 [raw_pointer_cast.cpp](raw_pointer_cast.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp)

- [ ] [aligned_struct · 为自定义缓冲区声明起始对齐](aligned_struct.cpp)
  - `aligned_struct` 作为共享存储结构的基类, 提供要求的字节对齐.
  - 验证 16 和 128 字节对齐, 并检查结构数组的每个元素保持 128 字节对齐.
  - 先修 无

- [ ] [is_rmem · 核对寄存器张量的地址空间标签](is_rmem.cpp)
  - `is_rmem` 通过指针或张量引擎的类型检查寄存器视图. 显式 GMEM 和 SMEM 标记会给出 false.
  - 用同一整数构造三种带标签的视图, 在编译期核对判断结果.
  - 先修 [make_gmem_ptr.cpp](make_gmem_ptr.cpp), [make_smem_ptr.cpp](make_smem_ptr.cpp), [make_rmem_ptr.cpp](make_rmem_ptr.cpp), [make_tensor.cpp](make_tensor.cpp), [make_layout.cpp](../layout/make_layout.cpp)

- [ ] [is_gmem · 判断视图是否带全局内存标签](is_gmem.cpp)
  - `is_gmem` 从 CuTe 指针或张量类型递归检查全局内存标签.
  - 同一底层存储包装成不同标签, 由静态断言检查类型判断.
  - 先修 [is_rmem.cpp](is_rmem.cpp)

- [ ] [is_smem · 判断视图是否带共享内存标签](is_smem.cpp)
  - `is_smem` 从 CuTe 指针或张量类型递归检查共享内存标签.
  - 同一底层存储包装成不同标签, 由静态断言检查类型判断.
  - 先修 [is_rmem.cpp](is_rmem.cpp)

- [ ] [uint_bit · 按逻辑位宽选无符号访问类型](uint_bit.cpp)
  - `uint_bit` 按指定位宽查找对应的整数类型，使用 type 取得结果。
  - 核对 32 位访问和 128 位向量访问对应的类型。
  - 先修 [uint128.cpp](uint128.cpp)

- [ ] [uint_bit_t · 直接取得按位宽选出的类型](uint_bit_t.cpp)
  - `uint_bit_t` 按编译期位数返回对应的无符号标量或宽向量类型。
  - 将两个 8 字节元素所需的位宽换算为一个 128 位访问类型。
  - 先修 [uint_bit.cpp](uint_bit.cpp)

- [ ] [uint_byte_t · 按字节数选择向量访问类型](uint_byte_t.cpp)
  - `uint_byte_t` 以字节为单位查询无符号访问类型。
  - 用四个 4 字节元素组成一组，核对查询返回 16 字节类型。
  - 先修 [uint_bit_t.cpp](uint_bit_t.cpp)

- [ ] [cute::filter · 消去广播和退化轴](filter.cpp)
  - `cute::filter` 过滤零步长模式, 去掉长度为一的模式并合并相邻的连续模式. Tensor 重载保留同一底层存储.
  - 对比布局和张量重载, 核对有效偏移及视图写回.
  - 先修 [filter_zeros.cpp](../layout/filter_zeros.cpp), [coalesce.cpp](../layout/coalesce.cpp), [make_tensor.cpp](make_tensor.cpp)

- [ ] [is_subbyte_v · 区分逻辑元素宽度不足一字节的类型](is_subbyte_v.cpp)
  - `is_subbyte_v` 区分逻辑元素宽度不足一字节的类型
  - 4 位整数和 E2M1 通过检查, 8 位整数与 float 不通过. 检查使用逻辑位宽.
  - 先修 [uint4.cpp](../../cutlass/numeric/uint4.cpp), [float_e2m1_t.cpp](../../cutlass/numeric/float_e2m1_t.cpp)

- [ ] [make_zip_tensor · 把同形张量组成逐位置的元组](make_zip_tensor.cpp)
  - `make_zip_tensor` 把同形张量组成逐位置的元组
  - 整数数据和浮点缩放因子仍各自存储. 通过 zip 视图依次读取同一坐标的两路值.
  - 先修 [make_tensor.cpp](make_tensor.cpp), [make_tuple.cpp](../layout/make_tuple.cpp)

- [ ] [unzip_tensor · 把 zip 张量还原为分量视图](unzip_tensor.cpp)
  - `unzip_tensor` 把 zip 张量还原为分量视图
  - 解包两个分量并确认仍分别引用原始的元素和因子.
  - 先修 [make_zip_tensor.cpp](make_zip_tensor.cpp)

- [ ] [compose · 为布局或张量应用新的索引映射](compose.cpp)
  - `compose` 为布局或张量应用新的索引映射
  - 对长度 8 的张量选取 4 个偶数槽位。写入新视图会改动原数组的对应位置。对 Layout 独立验证先算内层，再算外层。
  - 先修 [make_layout.cpp](../layout/make_layout.cpp), [make_tensor.cpp](make_tensor.cpp)

- [ ] [outer_partition · 固定块内坐标并取出各块对应的元素](outer_partition.cpp)
  - `outer_partition` 固定块内坐标并取出各块对应的元素
  - 把 12 个槽位按 3 个元素分块，再取每块内索引 1。结果为 1、4、7、10。
  - 先修 [make_layout.cpp](../layout/make_layout.cpp), [make_tensor.cpp](make_tensor.cpp)

- [ ] [is_tmem · 识别 TMEM 指针和封装它的迭代器](is_tmem.cpp)
  - `is_tmem` 识别 TMEM 指针和封装它的迭代器
  - 原始 float 指针返回 false。TMEM 指针以及带 iterator 成员类型的包装返回 true。
  - 先修 [make_tmem_ptr.cpp](make_tmem_ptr.cpp)

- [ ] [subbyte_iterator · 按 4 位元素访问相邻半字节](subbyte_iterator.cu)
  - `subbyte_iterator` 按 4 位元素访问相邻半字节
  - 启动一个 warp，每个线程写一个独立字节的两个半字节。核对读回的两个逻辑值和最终打包字节。
  - CUDA 目标架构 `sm_90a`
  - 先修 [uint4.cpp](../../cutlass/numeric/uint4.cpp)

- [ ] [make_step · 构造布局的步进控制元组](make_step.cpp)
  - `make_step` 构造布局的步进控制元组
  - 构造轴顺序 (1,0)，验证它同时保留两项的编译期常量类型和值。
  - 先修 [step.cpp](step.cpp), [get.cpp](../layout/get.cpp)

- [ ] [compact_order · 根据轴排序生成连续步长](compact_order.cpp)
  - `compact_order` 根据轴排序生成连续步长
  - 用三轴非默认顺序计算连续 stride。第 1 轴的单位步长为 1，第 0 轴的步长为 3，第 2 轴为 6。
  - 先修 [shape.cpp](../layout/shape.cpp), [step.cpp](step.cpp), [get.cpp](../layout/get.cpp)

- [ ] [is_underscore · 在编译期识别布局通配符](is_underscore.cpp)
  - `is_underscore` 在编译期识别布局通配符
  - 验证下划线可用于保留模式。普通整数常量 0 和普通运行期 int 都不会被判定为通配符。
  - 先修 [underscore.cpp](underscore.cpp)
