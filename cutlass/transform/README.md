# 经典 CUTLASS 线程映射与迭代器

从每线程坐标分配学到带边界谓词的片段和地址访问。

- [ ] [PitchLinearStripminedThreadMap · 按连续轴优先为一个 warp 分配向量访问](pitch_linear_stripmined_thread_map.cpp)
  - `PitchLinearStripminedThreadMap` 按连续轴优先为一个 warp 分配向量访问
  - 把 64×2 分给 32 个线程，每次访问 2 个值，核对起点以及每线程两次跨步轴访问。
  - 先修 [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp)

- [ ] [PredicatedTileIterator · 用边界谓词加载和存回片段](predicated_tile_iterator.cu)
  - `PredicatedTileIterator` 用边界谓词加载和存回片段
  - 一个 warp 访问宽度为 19 的逻辑张量，逐项核对 19 个有效元素及 13 个保持原值的越界槽。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pitch_linear_layout.cpp](../layout/pitch_linear_layout.cpp), [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp), [pitch_linear_stripmined_thread_map.cpp](pitch_linear_stripmined_thread_map.cpp)

- [ ] [PredicatedTileAccessIterator · 按有效谓词取地址并访问连续向量](predicated_tile_access_iterator.cu)
  - `PredicatedTileAccessIterator` 按有效谓词取地址并访问连续向量
  - 单 warp 逐 lane 检查谓词后读取向量地址，只允许 19 个有效访问写出结果。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pitch_linear_layout.cpp](../layout/pitch_linear_layout.cpp), [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp), [pitch_linear_stripmined_thread_map.cpp](pitch_linear_stripmined_thread_map.cpp), [aligned_array.cpp](../numeric/aligned_array.cpp)
