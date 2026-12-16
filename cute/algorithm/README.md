# 赋值、复制与乘加

先观察一次操作如何改变目标元素, 再把操作限制到指定坐标. 这些实验只用小数组.

- [ ] [fill / clear · 初始化张量](clear.cpp)
  - `fill` 将每个元素写成指定值
  - `clear` 将每个元素清零
  - 同一块存储先全部变成 7, 再全部变成 0.
  - 先修 [make_tensor.cpp](../tensor/make_tensor.cpp)

- [ ] [copy / make_fragment_like · 分配片段与复制数据](copy.cpp)
  - `copy` 把源张量的元素写入目标张量
  - `make_fragment_like` 按输入张量的形状和元素类型创建独立片段, 不自动复制值
  - copy 之后清空源, 目标仍为 5. 这和指针视图共享写入的行为不同.
  - 先修 [clear.cpp](clear.cpp)

- [ ] [copy_if · 逐元素控制写入](copy_if.cpp)
  - `copy_if` 只在谓词为真时复制对应元素, 其余目标位置保持原值
  - 目标初值为 -1. 中间的谓词为假, 对应位置仍是 -1, 不会自动补零.
  - 先修 [copy.cpp](copy.cpp)

- [ ] [copy_if · 按原坐标过滤分片](copy_if_partition.cpp)
  - `copy_if` 用坐标生成的布尔张量限制局部分片的复制范围
  - tiled_divide 和 local_partition 让线程 t 负责 t 与 t+2
  - make_identity_tensor 提供元素坐标, get<0> 取出下标生成谓词, copy_if 保持越界位置的哨兵值
  - 先修 [copy_if.cpp](copy_if.cpp), [tiled_divide.cpp](../tensor/tiled_divide.cpp), [local_partition.cpp](../tensor/local_partition.cpp)

- [ ] [make_tensor_like · 为带空位的视图创建紧凑副本](make_tensor_like.cpp)
  - `make_tensor_like` 按已有张量的形状和布局特征创建独立的紧凑存储
  - 原视图有 6 个元素但跨度为 7. 新张量有 6 个元素, 跨度也是 6. 复制后清空源不会影响目标.
  - 先修 [copy.cpp](copy.cpp), [cosize.cpp](../layout/cosize.cpp)

- [ ] [axpby · 缩放后相加](axpby.cpp)
  - `axpby` 对每个位置计算 alpha × x + beta × y, 结果写回 y
  - beta 为 -1 时得到 2×3 - 5 = 1. beta 为 0 时覆盖旧值, 得到 6.
  - 先修 [clear.cpp](clear.cpp)

- [ ] [gemm · 沿共同轴累加](gemm.cpp)
  - `gemm` 对二维输入 A(M,K) 与 B(N,K) 沿 K 计算内积并加到 C(M,N)
  - B 的每一行参与一次内积. C 初值为 1, 两个结果分别为 15 和 29, 可以看出原值参与了累加.
  - 先修 [clear.cpp](clear.cpp)

- [ ] [axpby · 有条件地更新旧值](axpby_if.cpp)
  - `axpby` 传入第五个参数时只更新谓词为真的目标元素
  - 左右两项得到 2×5 - 1 = 9. 中间一项即使输入非零也保持原值 -1.
  - 先修 [axpby.cpp](axpby.cpp), [copy_if.cpp](copy_if.cpp)
