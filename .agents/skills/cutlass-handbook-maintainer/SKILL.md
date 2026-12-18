---
name: cutlass-handbook-maintainer
description: 从真实调用提炼 CuTe 和 CUTLASS 原语, 扩展独立实验和学习进度.
---

1. 主分支学习范围为 FlashAttention-3, FlashMLA, DeepGEMM, MegaMoE 的 Hopper SM90/H20 源码实际调用的接口及必要先修, 以及用户指定的通用 CuTe 学习例子. 通用接口须能在 H20 使用. 完整通用手册保留在 `codex/hopper-full-handbook` 分支. 排除 Blackwell, Rubin 和 H20 不支持的早期架构专属接口及实验. 用 `python3 tools/scan.py 上游目录 项目名` 在本地分析调用. 外部项目, 出处, 源码摘录 (每段至多 10 行) 仅放在忽略的 codex-output/, 不提交. 用 `python3 tools/learning.py find 接口名` 对照已有知识点, 查 third-party/cutlass 头文件确认语义.
2. 基础实验只引入一个新原语. 先递归补齐其他原语, 用 prerequisites 指向已排在前面的 id. 每个常用公开成员独立成课. 指令家族中仅 tile 形状, 数据类型变化的类型归入一个知识点, 元数据 variants 记录可查询的具体变体, 少量代表性变体实跑. 操作数来源或饱和等运算语义不同可独立成课. 同一原语的不同用法在同一文件分作用域验证. 含元数据, 空行整文件最多 100 行, 超出才按用法拆分, 后篇依赖前篇并标明 continuation_of.
3. 组合实验 (lesson 为 combination) 只使用已学原语, primitives 为空, 沿先修链核对每个接口及本地辅助头 (别名和重载需人工确认). 组合实验不限行数. 禁止靠改成组合实验绕过新原语拆分. 可在设备端观察的行为优先用 CUDA 实跑, 使用真实 GMEM, SMEM 和每线程数据; 纯编译期类型或主机配置按接口所在端验证. CUDA 自写 kernel 默认一个 warp (32 线程), 确需多 warp 协作时用 warp_reason 写明原因. CUDA 原生接口无需另开先修课.
4. 按库模块和接口命名, demo-meta 写含义, 断言能验证的知识点和先修. 不加代码注释. 登记 curriculum.json; 按实际目标源码匹配更新 project_curriculum.json 的直接接口与代表实验 ID. 运行 `python3 tools/learning.py index` 生成总目录, 项目目录与主题索引, 项目先修自动递归展开并共享学习状态和完成时间. 新增项 learned 为 false, 已有示例新增代码后用 reset 路径重置.
5. PR 前执行 `python3 tools/learning.py progress`, `python3 tools/learning.py check` 和 `python3 -m unittest discover -s tests`. 用 GCC 和 Clang 运行 .cpp, NVCC 编译 .cu, 可用 H20 时实跑. 每个上游一个 PR, 已有 PR 继续更新.
