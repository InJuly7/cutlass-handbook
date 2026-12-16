# CUTLASS 接口手册

从 [学习目录](LEARNING.md) 进入主题. 每个 demo 都能独立运行. 先预测断言结果, 再用主题 README 的源码链接对照真实 kernel.

## 运行

需要 C++17 编译器和 CUDA Toolkit 头文件 (含 CCCL). 主机实验无需 GPU, 不测吞吐或设备同步.

```sh
git submodule update --init
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
mkdir -p codex-output
g++ -std=c++17 -Ithird-party/cutlass/include -I"$CUDA_HOME/include" cute/layout/transpose.cpp -o codex-output/demo
codex-output/demo
```

CUDA 示例 (.cu) 改用 `nvcc -std=c++17 -arch=sm_90a -Ithird-party/cutlass/include -Ithird-party/cutlass/tools/util/include cutlass/pipeline/state.cu -o codex-output/state`. 运行设备代码需要兼容的 GPU.

## 学习与扩展

在源码 demo-meta 改 learned, 在主题 README 勾选, 或在 LEARNING.md 改图标. 任一处已学即合并为已学. 执行 `python3 tools/learning.py progress` 同步并记录本地时间. 用 `python3 tools/learning.py reset cute.layout.transpose` 清除单项记录.

[维护步骤](.agents/skills/cutlass-handbook-maintainer/SKILL.md) · [结构化索引](index.json) · [源码扫描](sources/)

扫描在上游干净检出目录运行, 对 Git 跟踪的 C++ 和 CUDA 文件做词法筛选. 以 H20 (SM90) 为上限, 按路径和代码行剔除标明更新架构的候选, 混合分发文件仍需人工核对. 只把高频候选汇总提交到 sources, 全部匹配行保留在本地 codex-output/scan. 主题中的例子按固定版本源码手写缩小, 不要求上游工程可构建.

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
