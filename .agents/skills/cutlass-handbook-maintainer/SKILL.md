---
name: cutlass-handbook-maintainer
description: 从上游 CUTLASS 调用扩展可独立运行的 demo, 同步学习记录.
---

1. 读 curriculum.json 和先修示例. 按根 README 扫描干净的上游检出, 限定 C++ 和 CUDA, 仅选 H20 及以下架构. 核对调用前后的形状、步长和架构限制.
2. 先用 python3 tools/learning.py find 接口名 查元数据. 已覆盖的行为复用 demo, 补上来源. 新行为在 cute 或 cutlass 的主题目录下复制相近的 .cpp 或 .cu 元数据格式. id 为去掉扩展名的路径, 斜线换点. 设 learned 为 false. references 用提交和行号固定调用点. knowledge_points 仅写代码实际展示的行为.
3. 一个文件说明一个问题. 保留 demo-meta, 不加代码注释. 新摘录每段 1 到 10 行. 先执行操作再断言. 在 curriculum.json 登记顺序, 先修 id 必须排在前面.
4. 执行 python3 tools/learning.py index. 给已有示例添加代码后执行 python3 tools/learning.py reset 路径. 仅格式或来源调整保留进度. 有摘录的项目在更新索引后重新扫描生成源码页.
5. PR 前执行 python3 tools/learning.py progress, python3 tools/learning.py check 和 python3 -m unittest discover -s tests. 用 GCC 和 Clang 按 README 运行 .cpp, 用 NVCC 编译 .cu. 说明设备端验证范围.
