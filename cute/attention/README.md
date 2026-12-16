# FlashAttention 的线程内数据

从 flash_fwd_kernel.h 到 utils.h. 先把分数片段解释成行列视图以便按行归约, 再把浮点片段转换成下一次乘法需要的输入类型.

- [ ] [不搬数据地拆分 MMA 累加器](rows.cpp)
  - logical_divide 把长度 4 的首维拆成两个 2
  - make_layout 分别组合行列, 注意原首维的低位给列
  - 先修 [mma.cpp](../atom/mma.cpp) · [源码 1](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/utils.h#L186-L194)

- [ ] [把连续片段从 FP32 转成 FP16](convert.cu)
  - NumericArrayConverter 成批转换 cutlass::Array
  - make_rmem_ptr 给转换后的数组加寄存器标签, 视图不能超过数组寿命
  - 先修 [rows.cpp](rows.cpp) · [源码 1](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/utils.h#L228-L236)

- [ ] [按 head dimension 屏蔽尾列](head_mask.cpp)
  - 为 Q 的坐标张量重复 partition_S
  - 沿 K 生成谓词, 同一列在不同序列位置复用
  - 先修 [tiled_copy.cpp](../algorithm/tiled_copy.cpp) · [源码 1](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_fwd_kernel.h#L224-L259)
