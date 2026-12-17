# 赋值、复制与乘加

从改变目标张量的单个操作开始. 组合实验只使用已经介绍的接口.

- [ ] [fill · 写入同一个值](fill.cpp)
  - `fill` 将每个元素写成指定值
  - 每个位置都变为 7.
  - 先修 [make_tensor.cpp](../tensor/make_tensor.cpp)

- [ ] [clear · 将所有位置清零](clear.cpp)
  - `clear` 将每个元素清零
  - 先写入 7, 再清零, 三个位置都变为 0.
  - 先修 [fill.cpp](fill.cpp)

- [ ] [make_fragment_like · 创建独立片段](make_fragment_like.cpp)
  - `make_fragment_like` 按输入张量的形状和元素类型创建独立片段, 不自动复制值
  - 形状相同, 存储独立. 新片段不会自动复制原值.
  - 先修 [make_tensor.cpp](../tensor/make_tensor.cpp), [size.cpp](../layout/size.cpp)

- [ ] [copy · 分配片段与复制数据](copy.cpp)
  - `copy` 把源张量的元素写入目标张量
  - copy 之后清空源, 目标仍为 5. 这和指针视图共享写入的行为不同.
  - 先修 [clear.cpp](clear.cpp), [make_fragment_like.cpp](make_fragment_like.cpp)

- [ ] [copy_if · 逐元素控制写入](copy_if.cpp)
  - `copy_if` 只在谓词为真时复制对应元素, 其余目标位置保持原值
  - 目标初值为 -1. 中间的谓词为假, 对应位置仍是 -1, 不会自动补零.
  - 先修 [copy.cpp](copy.cpp)

- [ ] [组合 · 用原坐标过滤分片](copy_partition.cpp)
  - tiled_divide 和 local_partition 让线程 t 负责 t 与 t+2
  - make_identity_tensor 提供元素坐标, get<0> 取出下标生成谓词, copy_if 保持越界位置的哨兵值
  - 先修 [copy_if.cpp](copy_if.cpp), [tiled_divide.cpp](../tensor/tiled_divide.cpp), [local_partition.cpp](../tensor/local_partition.cpp)

- [ ] [make_tensor_like · 为带空位的视图创建紧凑副本](make_tensor_like.cpp)
  - `make_tensor_like` 按已有张量的形状和布局特征创建独立的紧凑存储
  - 原视图有 6 个元素但跨度为 7. 新张量有 6 个元素, 跨度也是 6. 复制后清空源不会影响目标.
  - 显式指定目标元素类型可以改变存储类型. 分配后仍需 copy 才写入转换后的值.
  - 先修 [copy.cpp](copy.cpp), [cosize.cpp](../layout/cosize.cpp), [value_type.cpp](../tensor/value_type.cpp)

- [ ] [axpby · 缩放相加与条件写回](axpby.cpp)
  - `axpby` 对每个位置计算 alpha × x + beta × y, 结果写回 y
  - beta 为 -1 时得到 2×3 - 5 = 1. beta 为 0 时直接覆盖旧值.
  - 第五个参数是谓词. 中间一项为假, 目标保持 -1.
  - 先修 [fill.cpp](fill.cpp)

- [ ] [gemm · 沿共同轴累加](gemm.cpp)
  - `gemm` 对二维输入 A(M,K) 与 B(N,K) 沿 K 计算内积并加到 C(M,N)
  - B 的每一行参与一次内积. C 初值为 1, 两个结果分别为 15 和 29, 可以看出原值参与了累加.
  - 四参数形式先用 K=1 演示独立的输出 D. 多次累加时把 D 同时作为输入和输出, 下一次才能接着旧结果加.
  - 先修 [fill.cpp](fill.cpp)

- [ ] [AutoVectorizingCopyWithAssumedAlignment · 声明复制可利用的对齐](auto_vector.cpp)
  - `AutoVectorizingCopyWithAssumedAlignment` 将对齐假设按位传给复制算法, 让它在布局允许时选择向量访问. 调用者保证实际地址对齐.
  - 两个数组都按 16 字节对齐. 128 表示位数, 验证 8 个元素的复制结果, 不推断实际指令宽度.
  - 先修 [copy.cpp](copy.cpp)

- [ ] [组合 · 用坐标谓词保护二维边缘块](predicated_copy_2d.cpp)
  - 线程块形状是 4×6, 逻辑矩阵是 3×5. 只有有效坐标写入, 其余位置保留哨兵值.
  - 先修 [copy_if.cpp](copy_if.cpp), [elem_less.cpp](../tensor/elem_less.cpp), [lazy_transform.cpp](../tensor/lazy_transform.cpp), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [组合 · 分块计算注意力并重标定旧输出](online_attention.cpp)
  - 依次处理两个 K/V tile. 第二个 tile 抬高最大分数时, 按相同尺度更新旧分母和旧输出.
  - 最后的输出和 log-sum-exp 与直接逐元素参考实现一致.
  - 先修 [gemm.cpp](gemm.cpp), [clear.cpp](clear.cpp), [make_tensor.cpp](../tensor/make_tensor.cpp)

- [ ] [组合 · 从 log-sum-exp 重算概率并求注意力梯度](attention_backward.cpp)
  - 从 QK 和前向 log-sum-exp 重算 P. 从输出和 dO 的内积求行校正项, 再得到 softmax 对 QK 的梯度.
  - 用 gemm 累加 dQ、dK、dV, 并以标量参考前向的中心差分逐项核对.
  - 先修 [online_attention.cpp](online_attention.cpp), [data.cpp](../tensor/data.cpp), [make_stride.cpp](../layout/make_stride.cpp)

- [ ] [组合 · 按 log-sum-exp 合并独立的 KV 分片](split_kv_combine.cpp)
  - 每个分片保存已归一化的局部输出和局部 log-sum-exp. 合并时按分片分母占全局分母的比例加权.
  - 验证空分片权重为零. 全部位置被遮蔽的行输出为零, log-sum-exp 为负无穷.
  - 先修 [online_attention.cpp](online_attention.cpp), [local_tile.cpp](../tensor/local_tile.cpp), [fill.cpp](fill.cpp)

- [ ] [组合 · 把 GEMM 的部分和送到拥有输出行的 rank](gemm_reduce_scatter.cpp)
  - 把 K 分给两个逻辑 rank, 各用 gemm 产生完整的行列部分和.
  - 用 local_tile 取每个目的 rank 的行块, 将两个部分和相加并加一次按列偏置, 与完整 GEMM 核对. 本例用单机主机缓冲模拟 rank.
  - 先修 [gemm.cpp](gemm.cpp), [clear.cpp](clear.cpp), [local_tile.cpp](../tensor/local_tile.cpp), [data.cpp](../tensor/data.cpp), [make_stride.cpp](../layout/make_stride.cpp)

- [ ] [组合 · 通过页表读取压缩 KV 并完成两次乘法](paged_mla.cpp)
  - 页表反转两个物理页的访问顺序, 最后一页只取一个 token.
  - 内容分数与位置分数在同一累加片段相加. 归一化后对压缩 KV 做加权并与逐项参考对照.
  - 先修 [gemm.cpp](gemm.cpp), [online_attention.cpp](online_attention.cpp), [make_stride.cpp](../layout/make_stride.cpp)

- [ ] [AutoVectorizingCopy · 选择默认的高对齐复制策略](auto_vectorizing_copy.cpp)
  - `AutoVectorizingCopy` 使用 128 位对齐假设，让复制算法按源和目标布局选择向量宽度。
  - 对齐源与目标的起始地址，实际复制 8 个整数并验证结果。
  - 先修 [auto_vector.cpp](auto_vector.cpp)

- [ ] [copy_aligned · 在对齐前提下复制连续张量](copy_aligned.cpp)
  - `copy_aligned` 在对齐前提下复制连续张量
  - 用 16 字节对齐的源和目的覆盖四个 int, 校验复制完成后所有目的元素等于输入.
  - 先修 [make_tensor.cpp](../tensor/make_tensor.cpp)

- [ ] [cooperative_copy · 按线程编号协作搬运整个 tile](cooperative_copy.cu)
  - `cooperative_copy` 按线程编号协作搬运整个 tile
  - 一个 warp 合作搬运 128 个连续 int, 各 lane 校验对应的四个共享内存元素.
  - CUDA 目标架构 `sm_90a`
  - 先修 [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp), [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [make_tensor.cpp](../tensor/make_tensor.cpp)
