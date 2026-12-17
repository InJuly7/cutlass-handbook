# 流水线状态

一个 warp 中每个线程独立推进自己的游标.

- [ ] [PipelineState · 区分槽号与轮次](pipeline_state.cu)
  - `PipelineState` 记录流水线游标, 递增时更新槽号和相位
  - 每次递增切换槽位, 每绕一圈翻转相位. 读写游标独立, 递增操作本身不等待数据.
  - 先修 无
