# CuTe 转发与调试工具

验证 host 和 device 通用的参数转发，以及设备端日志的线程筛选。

- [ ] [cute::forward · 保留转发参数的值类别](forward.cpp)
  - `cute::forward` 在 host 和 device 的模板调用中按推导出的类型转发实参。
  - 同一个转发函数将左值送到左值重载，将临时值送到右值重载。
  - 先修 无

- [ ] [cute::move · 允许接收方取得资源](move.cpp)
  - `cute::move` 把表达式转换成右值引用，使移动构造函数可用。
  - 从具名所有者初始化另一个所有者，核对指针和存储值已经转移。
  - 先修 无

- [ ] [thread0 · 只让整个网格的首线程执行](thread0.cu)
  - `thread0` 在设备端只选中第一个 block 的第一个线程。
  - 两个 block 各启动一个 warp，只允许索引 0 的线程写 1。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [cute::identity · 传回输入并保留引用属性](identity.cpp)
  - `cute::identity` 作为默认变换透传原参数，保留原类型和值类别。
  - 借助返回的左值引用修改原值，并验证静态整数透传结果。
  - 先修 [forward.cpp](forward.cpp)

- [ ] [cute::for_each · 将同一操作应用到元组的各轴](for_each.cpp)
  - `cute::for_each` 遍历元组的顶层元素，并按顺序调用传入的函数。
  - 分别核对每次调用收到的值和调用次数。
  - 先修 [make_tuple.cpp](../layout/make_tuple.cpp)

- [ ] [make_int_sequence · 核对长度 3 的 int 序列从 0 开始, 长度 0 产生空序列](make_int_sequence.cpp)
  - `make_int_sequence` 核对长度 3 的 int 序列从 0 开始, 长度 0 产生空序列
  - 核对长度 3 的 int 序列从 0 开始, 长度 0 产生空序列.
  - 先修 无

- [ ] [make_seq · 给定长度 4, 证明简写与同长度的 int 序列生成接口返回同一类型](make_seq.cpp)
  - `make_seq` 给定长度 4, 证明简写与同长度的 int 序列生成接口返回同一类型
  - 给定长度 4, 证明简写与同长度的 int 序列生成接口返回同一类型.
  - 先修 [make_int_sequence.cpp](make_int_sequence.cpp)

- [ ] [tuple_seq · 由三元素元组类型推导索引序列, 不读取元组值](tuple_seq.cpp)
  - `tuple_seq` 由三元素元组类型推导索引序列, 不读取元组值
  - 由三元素元组类型推导索引序列, 不读取元组值.
  - 先修 [make_seq.cpp](make_seq.cpp), [make_tuple.cpp](../layout/make_tuple.cpp)

- [ ] [bool_constant · 把布尔值保留在类型中](bool_constant.cpp)
  - `bool_constant` 把布尔值保留在类型中
  - 以 true 和 false 实例化两个类型, 让同一个泛型 lambda 在编译期选择不同返回值.
  - 先修 无

- [ ] [is_any_of_v · 查询类型是否属于候选列表](is_any_of_v.cpp)
  - `is_any_of_v` 查询类型是否属于候选列表
  - int 命中候选类型, const int 与 int 分别参与比较; 空候选列表返回 false.
  - 先修 无

- [ ] [is_std_integral · 辨别标准整数类型](is_std_integral.cpp)
  - `is_std_integral` 辨别标准整数类型
  - 接受普通整数和带 const 的整数. CuTe 自身的整数常量包装类型不属于该集合.
  - 先修 [int.cpp](../layout/int.cpp)

- [ ] [TikzColor_BWx8 · 按元素序号重复使用八种灰度](tikz_color_bwx8.cpp)
  - `TikzColor_BWx8` 提供 TikZ 布局可视化的颜色函数，索引每增加 8 重复。
  - 核对八个颜色的具体顺序及第二组八个索引的重复行为。
  - 先修 [print_latex.cpp](../atom/print_latex.cpp)
