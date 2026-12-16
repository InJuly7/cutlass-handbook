# 张量、坐标与切片

布局只计算偏移. Tensor 把访问数据的方式和布局结合起来. 先分清哪些对象共享内存, 哪些拥有独立存储.

- [ ] [make_tensor · 视图与独立存储](make_tensor.cpp)
  - `make_tensor` 用指针和布局创建借用原存储的视图, 用显式元素类型和静态形状可以创建自有存储
  - 写 view(1,2) 修改 data[5]. 写 owned 的同一坐标不会改变 data. 借用视图的寿命受原数组限制.
  - 先修 [make_layout.cpp](../layout/make_layout.cpp), [size.cpp](../layout/size.cpp)

- [ ] [make_tensor · 两个视图如何共享一次写入](make_tensor_alias.cpp)
  - `make_tensor` 同一指针配不同布局可得到指向相同元素的多个视图
  - 2×3 的行主序视图和 3×2 的列主序视图满足 a(i,j) 与 b(j,i) 引用同一元素.
  - 先修 [make_tensor.cpp](make_tensor.cpp), [major.cpp](../layout/major.cpp)

- [ ] [make_coord / _ · 固定一轴并保留另一轴](make_coord.cpp)
  - `make_coord` 把各轴索引组合成一个坐标
  - `_` 作为切片占位符时保留该轴, 其余轴按给定索引固定
  - a(1,_) 是第 2 行的视图. 修改 row(2) 会改变原张量的 a(1,2).
  - 先修 [make_tensor.cpp](make_tensor.cpp)

- [ ] [make_identity_tensor · 用坐标追踪元素](make_identity_tensor.cpp)
  - `make_identity_tensor` 创建按坐标返回坐标本身的张量, 无需存放一张坐标表
  - 切片后的下标 2 对应原坐标 (1,2). 可让坐标张量与数据经历同样的分块来检查边界.
  - 先修 [make_coord.cpp](make_coord.cpp)

- [ ] [tiled_divide · 块内位置与块编号](tiled_divide.cpp)
  - `tiled_divide` 把张量切成重复的小块, 首个模式表示块内坐标, 后续模式选择块
  - 长度 8 按 4 拆成两块. 第 1 号块的局部下标 0 对应原下标 4.
  - 先修 [make_identity_tensor.cpp](make_identity_tensor.cpp), [logical_divide.cpp](../layout/logical_divide.cpp)

- [ ] [local_partition · 按线程编号选取元素](local_partition.cpp)
  - `local_partition` 根据线程布局和线程编号取出该线程负责的元素视图
  - 两个线程交替取值. 编号 0 得到 0,2,4,6, 编号 1 得到 1,3,5,7. 划分不搬运数据.
  - 先修 [make_identity_tensor.cpp](make_identity_tensor.cpp)

- [ ] [local_tile / make_tile · 按块坐标选取元素](local_tile.cpp)
  - `local_tile` 按块形状和块坐标取局部视图, 未固定的块坐标成为保留轴
  - `make_tile` 把各轴的分块描述组合在一起. 此处两个整数分别是块的行数和列数.
  - 对 4×8 的坐标张量取 2×4 的块, 行块固定为 1. 两个列块交界处的原坐标分别为 (2,3) 和 (2,4).
  - 先修 [tiled_divide.cpp](tiled_divide.cpp)

- [ ] [select / Step · 把三轴坐标投影到两轴](select.cpp)
  - `select` 从元组按下标抽取指定轴
  - `Step` 用 X 略去不参与当前视图的轴, 让不同张量复用同一分块坐标
  - select<0,2> 从 (4,6,8) 取出 (4,8). Step 中间的 X 忽略第 1 轴, 仅改变这个轴的块号不会改变视图.
  - 先修 [local_tile.cpp](local_tile.cpp)

- [ ] [recast · 改变访问单位](recast.cpp)
  - `recast` 用新的元素类型解释同一段存储, 相应调整连续轴长度和步长
  - recast 沿连续轴把 8 个 half 合成一个访问单位
  - local_partition 在新单位上分工, 不能继续用原元素数作边界
  - 先修 [local_partition.cpp](local_partition.cpp), [major.cpp](../layout/major.cpp)

- [ ] [make_gmem_ptr / make_smem_ptr / make_rmem_ptr · 给指针标记地址空间](make_gmem_ptr.cpp)
  - `make_gmem_ptr` 标记全局内存指针
  - `make_smem_ptr` 标记共享内存指针
  - `make_rmem_ptr` 标记寄存器空间指针
  - 三个函数都不分配或搬运数据. 这里只用空指针检查类型标签, 不解引用.
  - 先修 [make_tensor.cpp](make_tensor.cpp)
