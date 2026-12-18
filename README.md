# CuTe / CUTLASS 原语手册

面向 Hopper SM90 (H20), 围绕 FlashAttention-3, FlashMLA, DeepGEMM 和 MegaMoE 的 CuTe/CUTLASS 源码建立先验知识, 并补充通用布局代数, 坐标迭代器与张量操作. 课程包含 400 个独立原语和 10 个组合实验, 共 414 个 demo, 其中 354 个 CUDA 源文件.

此前收录 1182 个独立原语的完整手册见 [codex/hopper-full-handbook](https://github.com/InJuly7/cutlass-handbook/tree/codex/hopper-full-handbook).

从 [形状, 步长与偏移](cute/layout/README.md) 开始. [完整学习顺序](LEARNING_ORDER.md) 按先修关系排列所有实验. [学习进度](LEARNING.md) 记录学习状态和时间. 每个主题先解释原语的含义, 再给出能用断言验证的结果和先修链接.

## 按目标项目学习

每份目录包含目标源码的接口, 全部先修和代表实验, 按先修关系独立排序. 共享 demo 的学习状态和时间统一同步.

- [FlashAttention-3](learning/LEARNING_FLASH_ATTN3.md)
- [FlashMLA](learning/LEARNING_FLASHMLA.md)
- [DeepGEMM](learning/LEARNING_DEEPGEMM.md)
- MegaMoE: [nv_dev](learning/LEARNING_MEGAMOE_NV_DEV.md), [PR #323](learning/LEARNING_MEGAMOE_PR323.md), [vLLM](learning/LEARNING_MEGAMOE_VLLM.md)

## 怎么读一个实验

- **基础实验**只引入一个新原语. 每个常用公开成员独立成课. 指令家族的 tile 形状和数据类型变体归为一个知识点, 在元数据 variants 中登记, 并验证代表性变体. 同一接口的多种用法在同一文件分段验证, 含元数据和空行最多 100 行. 超长时才拆成有先修关系的后篇.
- **组合实验**复用已学接口, 不限行数. 例如先读 [make_tiled_copy](cute/atom/make_tiled_copy.cu), [partition_S](cute/atom/partition_s.cu) 和 [partition_D](cute/atom/partition_d.cu), 再看 [按线程复制](cute/atom/tiled_copy.cu).
- **CUDA 实验**默认每个手写线程块使用一个 warp (32 个线程). 单线程发起的操作只由指定线程提交. 调用设备算子时, 线程分工由库配置决定.

## 第一个问题 - 坐标 (2,3) 为什么对应偏移 13?

约定用 (行,列) 表示坐标, 从 0 计数. 一个元素占一格, 行末可以留空位.

| 原语 | 它回答什么问题 | 这个例子的结果 |
|---|---|---|
| [make_shape](cute/layout/make_shape.cu) | 每个轴有多长? | (3,4) 表示 3 行 4 列 |
| [make_stride](cute/layout/make_stride.cu) | 沿各轴走一步, 偏移增加多少? | (5,1) 表示向下一行加 5, 向右一列加 1 |
| [make_layout](cute/layout/make_layout.cu) | 给定形状和步长, 怎样把坐标映射到偏移? | layout(2,3) = 2 * 5 + 3 * 1 = 13 |
| [size](cute/layout/size.cu) | 有多少个逻辑位置? | 3 * 4 = 12 |
| [cosize](cute/layout/cosize.cu) | 这些偏移共跨多少格? | 从 0 到 13, 包括两个空位, 共 14 格 |

下表每格是元素偏移. 第三行的末尾无需再留空位.

| 行 | 第 0 列 | 第 1 列 | 第 2 列 | 第 3 列 | 行间空位 |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 1 | 2 | 3 | 4 |
| 1 | 5 | 6 | 7 | 8 | 9 |
| 2 | 10 | 11 | 12 | 13 | 无 |

试着把行步长从 5 改成 0. 三行会指向同样的四格. 先预测 size 和 cosize, 再读 [cosize.cu](cute/layout/cosize.cu) 的三组断言. 接下来用 [make_tensor](cute/tensor/make_tensor.cu) 把布局和实际数据关联起来.

## 查一个接口

`python3 tools/learning.py find make_layout` 直接从 demo-meta 读取定义和验证结果. 优先匹配完整接口名, 找不到再搜索标题, 描述和知识点. 也可在 [结构化索引](index.json) 查询 primitives 和 variants.

## 运行

可在设备端观察的行为用 CUDA 实验在 H20 上验证, 纯编译期类型和主机专用接口用 C++ 验证, TMA 描述符等 CUDA 主机配置使用 NVCC. 在仓库根目录编译并运行第一个布局实验.

```sh
git submodule update --init
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
mkdir -p codex-output
"$CUDA_HOME/bin/nvcc" -std=c++17 -arch=sm_90a --expt-relaxed-constexpr -Ithird-party/cutlass/include cute/layout/make_layout.cu -o codex-output/demo
codex-output/demo
```

实验默认用断言验证, 打印接口同时查看输出. `tools/run.sh host` 运行全部 .cpp, `tools/run.sh build` 还会用 NVCC 编译 .cu. 在 H20 上用 `tools/run.sh h20` 编译并运行主机和 SM90a 实验. 指定只编译的示例生成 PTX. 设置 `CXX=clang++` 可切换主机编译器.

## 记录学习进度

修改 demo-meta 的 learned, 主题 README 的勾选框或 LEARNING.md 的 [ ] / [x] 标记, 运行 `python3 tools/learning.py progress`. 任一处标为已学即同步到其余两处, 并记录本机时区下的 MM-DD HH:MM 完成时间. 用 `python3 tools/learning.py reset cute.layout.cosize` 清除单项记录.

[维护规则](.agents/skills/cutlass-handbook-maintainer/SKILL.md)
