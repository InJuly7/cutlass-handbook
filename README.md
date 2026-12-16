# CUTLASS 接口手册

从 [学习目录](LEARNING.md) 进入主题. 每个 demo 都能独立运行. 先预测断言结果, 再用主题 README 的源码链接对照真实 kernel.

## 运行

需要 C++17 编译器和 CUDA Toolkit 头文件 (含 CCCL). 主机实验无需 GPU, 不测吞吐或设备同步.

```sh
git submodule update --init
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
mkdir -p codex-output
g++ -std=c++17 -Ithird-party/cutlass/include -Ithird-party/cutlass/tools/util/include -I"$CUDA_HOME/include" -I"$CUDA_HOME/include/cccl" cute/layout/transpose.cpp -o codex-output/demo
codex-output/demo
```

CUDA 示例 (.cu) 改用 `nvcc --expt-relaxed-constexpr -std=c++17 -arch=sm_90a -Ithird-party/cutlass/include -Ithird-party/cutlass/tools/util/include cutlass/pipeline/state.cu -o codex-output/state`. 运行设备代码需要兼容的 GPU.

批量验证用 `tools/run.sh host` 跑所有 .cpp. `tools/run.sh build` 还会编译 .cu. 在 H20 节点用 `tools/run.sh h20` 编译并运行全部断言. 默认 g++, 可设置 CXX=clang++.
本地复测使用 CUDA 13.0.88 和 glibc 2.41. 如果 CUDA 12.9 报 sinpi 或 cospi 的 noexcept 声明冲突, 可改用兼容的工具链并将 CUDA_HOME 指向对应目录.

## 学习与扩展

在源码 demo-meta 改 learned, 在主题 README 勾选, 或在 LEARNING.md 改图标. 任一处已学即合并为已学. 执行 `python3 tools/learning.py progress` 同步并记录本地时间. 用 `python3 tools/learning.py reset cute.layout.transpose` 清除单项记录.

[维护步骤](.agents/skills/cutlass-handbook-maintainer/SKILL.md) · [结构化索引](index.json) · [源码扫描](sources/)

扫描在上游干净检出目录运行, 对 Git 跟踪的 C++ 和 CUDA 文件做词法筛选. 以 H20 (SM90) 为上限, 按路径和代码行剔除标明更新架构的候选, 混合分发文件仍需人工核对. 只把高频候选汇总提交到 sources, 全部匹配行保留在本地 codex-output/scan. 主题中的例子按固定版本源码手写缩小, 不要求上游工程可构建.

## 先按问题选接口

| 要回答的问题 | 先读 | 自测 |
|---|---|---|
| 一个逻辑坐标落在哪个元素? | [转置](cute/layout/transpose.cpp) → [地址重排](cute/layout/swizzle.cpp) → [偏置广播](cutlass/scatter/bias.cpp) | 把偏置的行步长改成 N, 原来长度为 N 的数组还够吗? |
| 一个线程搬哪些元素? | [尾块](cute/copy/tail.cpp) → [线程复制](cute/algorithm/tiled_copy.cpp) → [Q 的谓词](cute/attention/head_mask.cpp) | 有效列从 5 改成 3, 4 行里应该保留几个元素? |
| MMA 如何解释同一组寄存器? | [输出分片](cute/atom/mma.cpp) → [加载视图](cute/atom/retile.cpp) → [按行归约](cute/attention/rows.cpp) | 先画出 lane 0 的四个输出位置, 再看哪个索引位控制列. |
| 怎样调用现成的矩阵乘? | [Gemm](cutlass/gemm/basic.cu) → [构建器](cutlass/gemm/builder.cu) → [变长分组](cutlass/grouped/grouped.cu) | 分清编译时的 tile shape 和运行时的 problem shape. 改 K 后哪些步长也要变? |
| Hopper 怎么重叠搬运与计算? | [事务字节数](cutlass/pipeline/bytes.cpp) → [流水线游标](cutlass/pipeline/state.cu) → [GMMA 描述符](cute/gmma/descriptor.cpp) | stage 从 2 增到 3, 哪些量会变? 单次搬运的字节数呢? |

### 在 H20 上追一遍调用链

以 NVIDIA 的 [wgmma_tma_sm90.cu](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L116-L306) 为例, 顺序按执行阶段排列.

1. 主机端用 `make_tma_atom` 绑定全局张量和单槽共享内存布局. 在设备端用 `tma_partition` 得到源和目标分片.
2. 生产者用 `arrive_and_expect_tx` 登记本轮 A 和 B 的总字节数. 两次 `copy` 共享同一个 barrier.
3. 消费者按 `read_state.index()` 选择槽位, 按 `phase()` 等待对应轮次. `warpgroup_arrive` 后执行 `gemm`, 用 `warpgroup_commit_batch` 提交.
4. 教程用 `warpgroup_wait<0>` 等待全部已提交的组, 再通知生产者可以覆盖这个槽. 只递增 PipelineState 无法替代这一步.

## 项目与入口

| 上游 | 从这里读 | 复现扫描 (传入上游目录) |
|---|---|---|
| [CUTLASS-Examples](sources/CUTLASS-Examples.md) | [转置与地址重排](cute/layout/README.md) | `python3 tools/scan.py REPO CUTLASS-Examples` |
| [cute-gemm](sources/cute-gemm.md) | [线程分工与寄存器视图](cute/atom/README.md) | `python3 tools/scan.py REPO cute-gemm` |
| [cfx-article-src](sources/cfx-article-src.md) | [TMA、流水线与融合](cutlass/pipeline/README.md) | `python3 tools/scan.py REPO cfx-article-src` |
| [cute-tutorial](sources/cute-tutorial.md) | [线程复制与矩阵乘加](cute/algorithm/README.md) | `python3 tools/scan.py REPO cute-tutorial --scope examples/cute/tutorial` |
| [cutlass-examples](sources/cutlass-examples.md) | [设备算子与构建器](cutlass/gemm/README.md) | `python3 tools/scan.py REPO cutlass-examples --scope examples --exclude examples/cute/tutorial/` |
| [DeepGEMM](sources/DeepGEMM.md) | [FP8 指令与描述符](cute/gmma/README.md) | `python3 tools/scan.py REPO DeepGEMM` |
| [flash-attention](sources/flash-attention.md) | [累加器布局与尾列保护](cute/attention/README.md) | `python3 tools/scan.py REPO flash-attention` |
| [flux](sources/flux.md) | [偏置广播与 CTA 调度](cutlass/scatter/README.md) | `python3 tools/scan.py REPO flux` |
| [flashinfer](sources/flashinfer.md) | [MLA 的向量化和两阶段 MMA](cute/mla/README.md) | `python3 tools/scan.py REPO flashinfer` |
| [TensorRT-LLM](sources/TensorRT-LLM.md) | [分组 GEMM 与对齐](cutlass/grouped/README.md) | `python3 tools/scan.py REPO TensorRT-LLM` |
