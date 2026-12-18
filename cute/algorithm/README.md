# 赋值, 复制与乘加

从改变目标张量的单个操作开始. 组合实验只使用已经介绍的接口.

- [ ] [fill - 写入同一个值](fill.cu)
  - `fill` 将每个元素写成指定值
  - 每个位置都变为 7.
  - 先修 [make_tensor.cu](../tensor/make_tensor.cu)

- [ ] [clear - 将所有位置清零](clear.cu)
  - `clear` 将每个元素清零
  - 先写入 7, 再清零, 三个位置都变为 0.
  - 先修 [fill.cu](fill.cu)

- [ ] [make_fragment_like - 创建独立片段](make_fragment_like.cu)
  - `make_fragment_like` 按输入张量的形状和元素类型创建独立片段, 不自动复制值
  - 形状相同, 存储独立. 新片段不会自动复制原值.
  - 先修 [make_tensor.cu](../tensor/make_tensor.cu), [size.cu](../layout/size.cu)

- [ ] [copy - 分配片段与复制数据](copy.cu)
  - `copy` 把源张量的元素写入目标张量
  - copy 之后清空源, 目标仍为 5. 这和指针视图共享写入的行为不同.
  - 先修 [clear.cu](clear.cu), [make_fragment_like.cu](make_fragment_like.cu)

- [ ] [make_tensor_like - 为带空位的视图创建紧凑副本](make_tensor_like.cu)
  - `make_tensor_like` 按已有张量的形状和布局特征创建独立的紧凑存储
  - 原视图有 6 个元素但跨度为 7. 新张量有 6 个元素, 跨度也是 6. 复制后清空源不会影响目标.
  - 显式指定目标元素类型可以改变存储类型. 分配后仍需 copy 才写入转换后的值.
  - 先修 [copy.cu](copy.cu), [cosize.cu](../layout/cosize.cu), [value_type.cu](../tensor/value_type.cu), [tensor_layout.cu](../tensor/tensor_layout.cu)

- [ ] [gemm - 沿共同轴累加](gemm.cu)
  - `gemm` 对二维输入 A(M,K) 与 B(N,K) 沿 K 计算内积并加到 C(M,N)
  - B 的每一行参与一次内积. C 初值为 1, 两个结果分别为 15 和 29, 可以看出原值参与了累加.
  - 四参数形式先用 K=1 演示独立的输出 D. 多次累加时把 D 同时作为输入和输出, 下一次才能接着旧结果加.
  - 先修 [fill.cu](fill.cu)

- [ ] [gemm - 由输入与输出的秩选择乘加形式](gemm_dispatch.cu)
  - `gemm` 根据 A, B, C 的秩选择线程本地乘加形式.
  - (V) x (V) -> (V): 默认标量乘加在 V=1 的片段上累加.
  - (M) x (N) -> (M,N): 外积将 A, B 的每对元素相乘并累加.
  - (V,M) x (V,N) -> (V,M,N): 显式保留每线程的值轴 V.
  - (V,M,K) x (V,N,K) -> (V,M,N): 保留值轴并沿 K 累加, 默认标量原子要求 V=1.
  - 先修 [gemm.cu](gemm.cu)

- [ ] [AutoVectorizingCopyWithAssumedAlignment - 声明复制可利用的对齐](auto_vector.cu)
  - `AutoVectorizingCopyWithAssumedAlignment` 将对齐假设按位传给复制算法, 让它在布局允许时选择向量访问. 调用者保证实际地址对齐.
  - 两个数组都按 16 字节对齐. 128 表示位数, 验证 8 个元素的复制结果, 不推断实际指令宽度.
  - 先修 [copy.cu](copy.cu)

- [ ] [组合 - 分块计算注意力并重标定旧输出](online_attention.cu)
  - 依次处理两个 K/V tile. 第二个 tile 抬高最大分数时, 按相同尺度更新旧分母和旧输出.
  - 最后的输出和 log-sum-exp 与直接逐元素参考实现一致.
  - 先修 [gemm.cu](gemm.cu), [clear.cu](clear.cu), [make_tensor.cu](../tensor/make_tensor.cu)

- [ ] [组合 - 从 log-sum-exp 重算概率并求注意力梯度](attention_backward.cu)
  - 从 QK 和前向 log-sum-exp 重算 P. 从输出和 dO 的内积求行校正项, 再得到 softmax 对 QK 的梯度.
  - 用 gemm 累加 dQ, dK, dV, 并以标量参考前向的中心差分逐项核对.
  - 先修 [online_attention.cu](online_attention.cu), [data.cu](../tensor/data.cu), [make_stride.cu](../layout/make_stride.cu)

- [ ] [组合 - 按 log-sum-exp 合并独立的 KV 分片](split_kv_combine.cu)
  - 每个分片保存已归一化的局部输出和局部 log-sum-exp. 合并时按分片分母占全局分母的比例加权.
  - 验证空分片权重为零. 全部位置被遮蔽的行输出为零, log-sum-exp 为负无穷.
  - 先修 [online_attention.cu](online_attention.cu), [local_tile.cu](../tensor/local_tile.cu), [fill.cu](fill.cu)

- [ ] [axpby - 缩放相加与条件写回](axpby.cu)
  - `axpby` 对每个位置计算 alpha * x + beta * y, 结果写回 y
  - beta 为 -1 时得到 2x3 - 5 = 1. beta 为 0 时直接覆盖旧值.
  - 第五个参数是谓词. 中间一项为假, 目标保持 -1.
  - 先修 [fill.cu](fill.cu)

- [ ] [copy_if - 逐元素控制写入](copy_if.cu)
  - `copy_if` 只在谓词为真时复制对应元素, 其余目标位置保持原值
  - 目标初值为 -1. 中间的谓词为假, 对应位置仍是 -1, 不会自动补零.
  - 从全局内存复制到共享内存时, 每个 lane 负责两个值, 掩码控制第二项是否复制.
  - 先修 [copy.cu](copy.cu), [make_gmem_ptr.cu](../tensor/make_gmem_ptr.cu), [make_smem_ptr.cu](../tensor/make_smem_ptr.cu)
