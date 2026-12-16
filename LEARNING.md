# 学习进度 0/34

✅ 已学 · ⬜ 未学

<details open><summary>cute · 0/23</summary>

<details><summary>cute/layout · 0/3</summary>

[主题说明](cute/layout/README.md)

- ⬜ [交换步长得到转置视图](cute/layout/transpose.cpp)
- ⬜ [行尾补一格要分配多少空间?](cute/layout/padding.cpp)
- ⬜ [用 XOR 重排共享内存地址](cute/layout/swizzle.cpp)

</details>

<details><summary>cute/copy · 0/2</summary>

[主题说明](cute/copy/README.md)

- ⬜ [只复制最后一个 tile 的有效元素](cute/copy/tail.cpp)
- ⬜ [转置时如何保护右下角的残块?](cute/copy/transpose_tile.cpp)

</details>

<details><summary>cute/atom · 0/4</summary>

[主题说明](cute/atom/README.md)

- ⬜ [沿 K 保留归约循环](cute/atom/k_tiles.cpp)
- ⬜ [从 SM80 指令推导每个 lane 的输出](cute/atom/mma.cpp)
- ⬜ [用 LDSM 的复制视图解释 A 片段](cute/atom/retile.cpp)
- ⬜ [为什么每个 lane 输出 4 个 half 却只传 2 个寄存器?](cute/atom/registers.cpp)

</details>

<details><summary>cute/algorithm · 0/6</summary>

[主题说明](cute/algorithm/README.md)

- ⬜ [每个线程复制两个元素](cute/algorithm/tiled_copy.cpp)
- ⬜ [一次搬 4 个 float 时怎样检查尾部?](cute/algorithm/vector_mask.cpp)
- ⬜ [验证 CuTe 的 B(N,K) 和写回公式](cute/algorithm/sgemm.cpp)
- ⬜ [用一个 CTA 坐标同时切出 A, B, C](cute/algorithm/project.cpp)
- ⬜ [输入越界补零, 输出越界保留原值](cute/algorithm/bounds.cpp)
- ⬜ [SM80 提交两组复制, 先消费第一组](cute/algorithm/async_copy.cu)

</details>

<details><summary>cute/gmma · 0/2</summary>

[主题说明](cute/gmma/README.md)

- ⬜ [从 N 推导每线程的 FP32 累加器](cute/gmma/fp8.cpp)
- ⬜ [解读 K 连续的共享内存描述符](cute/gmma/descriptor.cpp)

</details>

<details><summary>cute/attention · 0/3</summary>

[主题说明](cute/attention/README.md)

- ⬜ [不搬数据地拆分 MMA 累加器](cute/attention/rows.cpp)
- ⬜ [把连续片段从 FP32 转成 FP16](cute/attention/convert.cu)
- ⬜ [按 head dimension 屏蔽尾列](cute/attention/head_mask.cpp)

</details>

<details><summary>cute/mla · 0/3</summary>

[主题说明](cute/mla/README.md)

- ⬜ [按 128 位重新划分 FP16 行](cute/mla/vector.cpp)
- ⬜ [转置 KV 并保留流水线槽位](cute/mla/stages.cpp)
- ⬜ [同一解码过程切换两种 MMA](cute/mla/phases.cpp)

</details>

</details>

<details open><summary>cutlass · 0/11</summary>

<details><summary>cutlass/pipeline · 0/4</summary>

[主题说明](cutlass/pipeline/README.md)

- ⬜ [TMA 一次到达应登记多少字节](cutlass/pipeline/bytes.cpp)
- ⬜ [环形缓冲的槽位和相位](cutlass/pipeline/state.cu)
- ⬜ [把线性组合写成嵌套 EVT](cutlass/pipeline/evt.cu)
- ⬜ [SM90 用 TMA 往返复制一块矩阵](cutlass/pipeline/tma.cu)

</details>

<details><summary>cutlass/gemm · 0/3</summary>

[主题说明](cutlass/gemm/README.md)

- ⬜ [用 Gemm::Arguments 发起列主序 SGEMM](cutlass/gemm/basic.cu)
- ⬜ [GemmUniversal 分开指定矩阵跨度与行步长](cutlass/gemm/universal.cu)
- ⬜ [组装并执行 SM90 半精度 GEMM](cutlass/gemm/builder.cu)

</details>

<details><summary>cutlass/scatter · 0/2</summary>

[主题说明](cutlass/scatter/README.md)

- ⬜ [C 广播而 D 不广播](cutlass/scatter/bias.cpp)
- ⬜ [按通信分段重排 CTA 的访问顺序](cutlass/scatter/segment.cpp)

</details>

<details><summary>cutlass/grouped · 0/2</summary>

[主题说明](cutlass/grouped/README.md)

- ⬜ [检查每组的主维步长](cutlass/grouped/strides.cpp)
- ⬜ [一次启动两个不同尺寸的 GEMM](cutlass/grouped/grouped.cu)

</details>

</details>
