---
name: cutlass-handbook-maintainer
description: 按 CuTe 和 CUTLASS 公开原语组织独立实验, 维护先修关系和学习进度.
---

1. 从调用中提取接口名, 用 `python3 tools/learning.py find 接口名` 查已有定义和先修. 对照 third-party/cutlass 头文件确认参数、返回值或副作用和适用条件. 只把外部仓库当作选题线索, 按 demo id 将固定版本的调用链接放在 sources/references.json. 有摘录的项目保留 sources/notices/ 下的许可, 索引更新后运行 `python3 tools/scan.py 上游目录 项目名`, 每段至多 10 行.
2. 按库的模块分类. 从最小原语开始, 先补齐读懂示例所需的概念. 例如 make_shape 和 make_stride 分别定义范围和步长, make_layout 组合两者, size 与 cosize 分别度量元素数和地址跨度. 禁止按项目、算子、优化场景命名课程.
3. 一个 demo 聚焦一个接口或一组必须配对的操作. 文件名体现接口, title 以原语名开头 (多个用 / 分隔), 用 · 连接学习问题. demo-meta 的 primitives 逐个写明接口和语义, knowledge_points 写可验证的具体结果, prerequisites 引用排在前面的稳定 id. 只有元数据注释. 用最少数据和断言隔离行为, 避免为讲接口实现完整算子.
4. 在 curriculum.json 登记顺序. 新增项 learned 为 false. 运行 `python3 tools/learning.py index`, 给已有示例添加代码后用 reset 路径重置. 先修、标题和检索结果都应让初学者直接找到接口含义, 离开任何上游项目也能读懂.
5. PR 前执行 `python3 tools/learning.py progress`, `python3 tools/learning.py check` 和 `python3 -m unittest discover -s tests`. 用 GCC 和 Clang 运行 .cpp, NVCC 编译 .cu, 能使用 H20 时实跑. 同一上游的改动更新同一 PR.
