# 流水线状态

槽位决定当前访问哪块存储, 相位区分环形缓冲的不同轮次.

- [ ] [PipelineState · 区分槽号与轮次](pipeline_state.cu)
  - `PipelineState` 记录流水线游标, 递增时更新槽号和相位
  - PipelineState 的 index 循环复用, phase 每圈翻转
  - 读写游标独立递增, 改变游标本身不会等待 barrier
  - 先修 无
