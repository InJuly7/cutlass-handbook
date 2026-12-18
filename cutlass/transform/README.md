# 经典 CUTLASS 线程映射与迭代器

从每线程坐标分配学到带边界谓词的片段和地址访问。

- [ ] [PitchLinearStripminedThreadMap · 按连续轴优先为一个 warp 分配向量访问](pitch_linear_stripmined_thread_map.cpp)
  - `PitchLinearStripminedThreadMap` 按连续轴优先为一个 warp 分配向量访问
  - 把 64×2 分给 32 个线程，每次访问 2 个值，核对起点以及每线程两次跨步轴访问。
  - 连续轴向量数超过一个 warp 时，每线程按两列向量、三行遍历 128×3 tile。Iterations::kCount 给出 6 次向量访问，逐一核对覆盖。
  - 先修 [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp)

- [ ] [PredicatedTileIterator · 用边界谓词加载和存回片段](predicated_tile_iterator.cu)
  - `PredicatedTileIterator` 用边界谓词加载和存回片段
  - 一个 warp 访问宽度为 19 的逻辑张量，逐项核对 19 个有效元素及 13 个保持原值的越界槽。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pitch_linear_layout.cpp](../layout/pitch_linear_layout.cpp), [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp), [pitch_linear_stripmined_thread_map.cpp](pitch_linear_stripmined_thread_map.cpp)

- [ ] [PredicatedTileIterator::TensorCoord · 读取输入迭代器的坐标类型](predicated_tile_iterator_tensor_coord.cu)
  - `PredicatedTileIterator::TensorCoord` 取得迭代器的逻辑范围和分块偏移所用的坐标类型。
  - 同一个 1×32 输入 tile 使用行主序布局时，迭代器公开的坐标类型是 MatrixCoord。
  - CUDA 目标架构 `sm_90a`
  - 先修 [predicated_tile_iterator.cu](predicated_tile_iterator.cu), [row_major_tensor_coord.cpp](../layout/row_major_tensor_coord.cpp), [matrix_coord.cpp](../layout/matrix_coord.cpp), [matrix_shape.cpp](../layout/matrix_shape.cpp)

- [ ] [PredicatedTileIterator::Fragment · 保存一次迭代中线程读取的完整片段](tile_iterator_fragment.cu)
  - `PredicatedTileIterator::Fragment` 保存一次迭代中线程读取的完整片段
  - 一个 warp 传输四行。每个线程的 Fragment 保存四次双元素读取，边界外的行和列保持哨兵值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [predicated_tile_iterator.cu](predicated_tile_iterator.cu)

- [ ] [PredicatedTileAccessIterator · 按有效谓词取地址并访问连续向量](predicated_tile_access_iterator.cu)
  - `PredicatedTileAccessIterator` 按有效谓词取地址并访问连续向量
  - 单 warp 逐 lane 检查谓词后读取向量地址，只允许 19 个有效访问写出结果。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pitch_linear_layout.cpp](../layout/pitch_linear_layout.cpp), [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp), [pitch_linear_stripmined_thread_map.cpp](pitch_linear_stripmined_thread_map.cpp), [aligned_array.cpp](../numeric/aligned_array.cpp)

- [ ] [PredicatedTileAccessIterator::ThreadMap · 取回按向量访问的输入线程图](predicated_tile_access_iterator_thread_map.cu)
  - `PredicatedTileAccessIterator::ThreadMap` 取回按向量访问的输入线程图
  - 从输入迭代器读取公开类型 ThreadMap，核对它与构造时传入的线程图类型相同。
  - CUDA 目标架构 `sm_90a`
  - 先修 [predicated_tile_access_iterator.cu](predicated_tile_access_iterator.cu)

- [ ] [PredicatedTileAccessIterator::add_tile_offset · 从余块推进到完整 tile](predicated_tile_access_iterator_add_tile_offset.cu)
  - `PredicatedTileAccessIterator::add_tile_offset` 按逻辑 tile 坐标移动带谓词的访问迭代器
  - 沿行主序矩阵的列推进。第一步越过先处理的 16 列余块，第二步跨越完整的 32 列。
  - CUDA 目标架构 `sm_90a`
  - 先修 [predicated_tile_access_iterator.cu](predicated_tile_access_iterator.cu), [matrix_shape.cpp](../layout/matrix_shape.cpp), [row_major.cpp](../layout/row_major.cpp)

- [ ] [PredicatedTileAccessIterator::AccessType · 读取一次向量访问的元素类型和对齐](tile_access_iterator_access_type.cu)
  - `PredicatedTileAccessIterator::AccessType` 读取一次向量访问的元素类型和对齐
  - 模板传入两个 int 的对齐访问类型。验证它占 8 字节，并可从四元素线程向量中拆成两次访问。
  - CUDA 目标架构 `sm_90a`
  - 先修 [predicated_tile_access_iterator.cu](predicated_tile_access_iterator.cu)

- [ ] [PitchLinearWarpRakedThreadMap · 用二维 lane 网格分配向量访问](pitch_linear_warp_raked_thread_map.cpp)
  - `PitchLinearWarpRakedThreadMap` 用二维 lane 网格分配向量访问
  - 一个 warp 以 8×4 排列领取 8 元素向量。逐一核对 32 个线程的起始坐标和下一行组的步幅。
  - 用两列、四行的访问网格验证 Iterations::kCount。主循环按每线程的 8 次向量访问分配拷贝。
  - 先修 [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp)

- [ ] [PitchLinearWarpRakedThreadMap::kElementsPerAccess · 读取每次向量访问的元素数](pitch_linear_warp_raked_thread_map_elements_per_access.cpp)
  - `PitchLinearWarpRakedThreadMap::kElementsPerAccess` 读取一次向量访问覆盖的元素数
  - FP16 线程图每次访问 8 个元素，UINT8 线程图每次访问 16 个元素，两种访问各占 16 字节。
  - 先修 [pitch_linear_warp_raked_thread_map.cpp](pitch_linear_warp_raked_thread_map.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [PitchLinearWarpRakedThreadMap::kThreads · 读取 warp-raked 线程图的参与线程数](pitch_linear_warp_raked_thread_map_threads.cpp)
  - `PitchLinearWarpRakedThreadMap::kThreads` 读取 warp-raked 线程图的参与线程数
  - 对同一 tile 构造单 warp 和四 warp 的线程图，核对公开线程数分别是 32 和 128。
  - 先修 [pitch_linear_warp_raked_thread_map_elements_per_access.cpp](pitch_linear_warp_raked_thread_map_elements_per_access.cpp)

- [ ] [TransposePitchLinearThreadMap · 重排交错布局的线程访问](transpose_pitch_linear_thread_map.cpp)
  - `TransposePitchLinearThreadMap` 交换既有线程映射的连续轴与跨步轴访问次数，并用新 lane 网格计算偏移
  - 转置前每线程访问两个连续向量。转换为共享内存线程映射后，每线程访问两个跨步向量。
  - 一个 warp 从 32×1 改成 8×4 的 lane 网格，核对每个 lane 的初始坐标与跨步方向增量。
  - 先修 [pitch_linear_warp_raked_thread_map.cpp](pitch_linear_warp_raked_thread_map.cpp)

- [ ] [RegularTileIterator · 用一个 warp 在规则 tile 与共享内存之间传入传出片段](regular_tile_iterator.cu)
  - `RegularTileIterator` 用一个 warp 在规则 tile 与共享内存之间传入传出片段
  - 每个 lane 写两行中的一个元素。逐项核对整块 64 个已知有效的位置，覆盖片段的存和取。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pitch_linear_layout.cpp](../layout/pitch_linear_layout.cpp), [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp), [pitch_linear_stripmined_thread_map.cpp](pitch_linear_stripmined_thread_map.cpp)

- [ ] [RegularTileIterator::add_tile_offset · 沿连续和跨距坐标移动规则 tile](regular_tile_iterator_add_tile_offset.cu)
  - `RegularTileIterator::add_tile_offset` 沿连续和跨距坐标移动规则 tile
  - 一个 warp 在行距 64 的共享内存中移动一个 2×32 tile，再倒退复位并核对读取值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [regular_tile_iterator.cu](regular_tile_iterator.cu)

- [ ] [RegularTileAccessIterator · 获取规则 tile 的共享内存向量地址](regular_tile_access_iterator.cu)
  - `RegularTileAccessIterator` 获取规则 tile 的共享内存向量地址
  - 一个 warp 对规则 2×32 tile 的两次访问核对 lane 对应的两个位置。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pitch_linear_layout.cpp](../layout/pitch_linear_layout.cpp), [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp), [pitch_linear_stripmined_thread_map.cpp](pitch_linear_stripmined_thread_map.cpp)

- [ ] [RegularTileAccessIterator::add_tile_offset · 沿连续和跨距坐标移动规则 tile](regular_tile_access_iterator_add_tile_offset.cu)
  - `RegularTileAccessIterator::add_tile_offset` 沿连续和跨距坐标移动规则 tile
  - 一个 warp 在行距 64 的共享内存中移动一个 2×32 tile，再倒退复位并核对读取值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [regular_tile_access_iterator.cu](regular_tile_access_iterator.cu)

- [ ] [PredicatedTileAccessIteratorDesc · 保存访问迭代器计算指针增量所需的形状](predicated_tile_access_iterator_desc.cpp)
  - `PredicatedTileAccessIteratorDesc` 保存访问迭代器计算指针增量所需的形状
  - 显式给出元素位宽、推进轴、线程块范围、每线程迭代次数和访问间距，并核对三个坐标字段。
  - 先修 无

- [ ] [MakePredicatedTileAccessIteratorDesc · 从布局和线程映射生成访问迭代器描述符](make_predicated_tile_access_iterator_desc.cpp)
  - `MakePredicatedTileAccessIteratorDesc` 从布局和线程映射生成访问迭代器描述符
  - 用相同的 64×8 线程映射分别配置两个推进轴。描述符保留元素位宽、迭代次数和步距。
  - 先修 [predicated_tile_access_iterator_desc.cpp](predicated_tile_access_iterator_desc.cpp), [pitch_linear_layout.cpp](../layout/pitch_linear_layout.cpp), [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp), [pitch_linear_warp_raked_thread_map.cpp](pitch_linear_warp_raked_thread_map.cpp)

- [ ] [PredicatedTileAccessIteratorParams · 预计算移到下一次访问及下一 tile 的字节增量](predicated_tile_access_iterator_params.cpp)
  - `PredicatedTileAccessIteratorParams` 预计算移到下一次访问及下一 tile 的字节增量
  - 以 32 位元素和 40 元素 pitch 比较沿两个轴推进时的字节数，包括从最后一次访问跳到下一 tile。
  - 先修 [predicated_tile_access_iterator_desc.cpp](predicated_tile_access_iterator_desc.cpp)

- [ ] [PredicatedVectorAccessIterator · 从向量中取得带边界谓词的读地址](predicated_vector_access_iterator.cu)
  - `PredicatedVectorAccessIterator` 从向量中取得带边界谓词的读地址
  - 验证每四个 lane 共享同一列向量分工，逻辑长度 20 的偏置向量中仅有效的二元访问可读。
  - CUDA 目标架构 `sm_90a`
  - 先修 [matrix_shape.cpp](../layout/matrix_shape.cpp)

- [ ] [VectorIterator · 把向量访问聚合为每个 lane 的寄存器片段](vector_iterator.cu)
  - `VectorIterator` 把向量访问聚合为每个 lane 的寄存器片段
  - 将 20 个有效值从偏置向量载入，按访问顺序重组成完整输出并核对屏蔽位置填零。
  - CUDA 目标架构 `sm_90a`
  - 先修 [matrix_shape.cpp](../layout/matrix_shape.cpp), [predicated_vector_access_iterator.cu](predicated_vector_access_iterator.cu)

- [ ] [VectorIterator::Fragment · 向量输入迭代器的线程片段类型](vector_iterator_fragment.cu)
  - `VectorIterator::Fragment` 向量输入迭代器的线程片段类型。
  - 在 8×32 tile 中改变向量访问宽度，核对片段仍有八个 FP32 元素。将连续轴扩大到 64 后，片段有十六个元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [vector_iterator.cu](vector_iterator.cu), [array.cpp](../numeric/array.cpp)

- [ ] [PredicatedTileAccessIteratorPredicates · 独立计算每次 tile 访问的边界谓词](predicated_tile_access_iterator_predicates.cu)
  - `PredicatedTileAccessIteratorPredicates` 独立计算每次 tile 访问的边界谓词
  - 对 32 列 tile 的 19 列逻辑范围核对每个 lane 的掩码，然后清空并重新启用掩码。
  - CUDA 目标架构 `sm_90a`
  - 先修 [aligned_array.cpp](../numeric/aligned_array.cpp), [pitch_linear_layout.cpp](../layout/pitch_linear_layout.cpp), [pitch_linear_shape.cpp](../layout/pitch_linear_shape.cpp), [pitch_linear_stripmined_thread_map.cpp](pitch_linear_stripmined_thread_map.cpp)

- [ ] [cutlass::reorder_tensor · 按新布局重排显存中的张量](reorder_tensor.cu)
  - `cutlass::reorder_tensor` 对同一逻辑坐标重新排列物理地址。原地重载经临时设备缓冲写回。
  - 将 16×128 矩阵从行主序改为列主序，逐个核对线性地址上的数值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [make_layout.cpp](../../cute/layout/make_layout.cpp), [make_stride.cpp](../../cute/layout/make_stride.cpp)
