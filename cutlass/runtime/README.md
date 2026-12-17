# 运行时状态

检查库提供的状态与运行时参数.

- [ ] [CommandLine · 读取命令行参数](command_line.cpp)
  - `CommandLine` 将 --名称=值 的选项解析成可按名称读取的参数.
  - 用数组构造两个选项, 将数字字符串读成整数.
  - 先修 无

- [ ] [CommandLine::tokenize · 以指定分隔符拆分参数字符串](command_line_tokenize.cpp)
  - `CommandLine::tokenize` 根据目标容器类型追加字段名，或追加键和值的配对。可分别指定字段分隔符和键值分隔符。
  - 拆分 128x64x32 及 m=128,n=64,k。核对追加行为及末项缺少值时的空字符串。
  - 先修 [command_line.cpp](command_line.cpp)

- [ ] [cute::device_init · 选择并检查 CUDA 设备](device_init.cu)
  - `cute::device_init` 选择指定 CUDA 设备并查询显存与设备信息。quiet 参数控制设备信息输出。
  - 选择最后一个可见设备并关闭打印，再读取当前设备编号核对。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [DeviceAllocation · 持有可重置的设备存储](device_allocation.cu)
  - `DeviceAllocation` 设备内存的所有权随对象生存期管理. reset 可以替换或释放缓冲区.
  - 先分配 4 个元素, 重置为 8 个, 最后释放并核对空指针.
  - 先修 无

- [ ] [cutlass::device_memory::copy_device_to_device · 按元素数复制设备缓冲区](copy_device_to_device.cu)
  - `cutlass::device_memory::copy_device_to_device` 把指定数量的元素从一个设备地址复制到另一设备地址，可传入缓冲区内部的有效地址。
  - 源第 2、3 个整数覆盖目标第 2、3 个整数，目标首尾保留原值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_allocation.cu](device_allocation.cu)

- [ ] [KernelHardwareInfo · 读取设备的 SM 数量](kernel_info.cu)
  - `KernelHardwareInfo` 保存传给设备调度器的设备编号和 SM 数量. 提供查询当前设备属性的入口.
  - 从 CUDA 查询设备编号, 两种入口返回相同的 SM 数.
  - 先修 无

- [ ] [BlockCompareEqual · 验证设备缓冲区的逐位相等](block_compare_equal.cu)
  - `BlockCompareEqual` 比较两个设备地址指定的连续元素范围, 返回逐位比较结果.
  - 相同输入返回 true. 只改最后一项后返回 false.
  - 先修 [device_allocation.cu](device_allocation.cu)

- [ ] [BlockCompareRelativelyEqual · 按容差比较设备缓冲区](block_compare_relatively_equal.cu)
  - `BlockCompareRelativelyEqual` 比较两个连续设备缓冲区. 浮点差值由 epsilon 与元素量级决定, 接近零时使用 nonzero_floor.
  - 验证轻微扰动的非零元素与近零元素均可通过, 只增大近零误差后比较失败.
  - 先修 [block_compare_equal.cu](block_compare_equal.cu)

- [ ] [BlockFillRandomUniform · 生成范围内的均匀随机元素](block_fill_uniform.cu)
  - `BlockFillRandomUniform` 按指定种子、范围、元素数填充一段设备存储. 调用参数中上界在下界之前.
  - 把 [-2,3] 的 32 个结果回读主机, 逐项检查范围.
  - 先修 [device_allocation.cu](device_allocation.cu)

- [ ] [canonical_lane_idx · 取得 warp 内的 lane 编号](canonical_lane_idx.cu)
  - `canonical_lane_idx` 返回执行线程的 warp 内编号，适合选择单 lane 发出命令.
  - 一个 warp 中每个线程验证返回值，lane 0 单独写出观察值.
  - 先修 无

- [ ] [cutlass::arch::LaneId · 读取 warp 内的硬件 lane 编号](arch_lane_id.cu)
  - `cutlass::arch::LaneId` 读取 laneid 寄存器，返回当前线程在 warp 内的编号.
  - 一个 warp 中每个线程核对硬件 lane 编号，由 lane 0 写出 warp 共用的值.
  - 先修 无

- [ ] [cutlass::arch::synclog_setup · 准备设备同步日志](synclog_setup.cu)
  - `cutlass::arch::synclog_setup` 启用 CUTLASS_ENABLE_SYNCLOG 后为可见设备分配或清零同步日志缓冲区.
  - 两次初始化保留同一缓冲地址. 模拟已写入一字后再次初始化, 核对写入计数清零.
  - CUDA 目标架构 `sm_90a`
  - NVCC 需要 `-rdc=true` 以链接设备变量.
  - 先修 无

- [ ] [launch_dependent_grids · 在生产者内发出依赖启动信号](launch_dependent_grids.cu)
  - `launch_dependent_grids` 给运行时发出允许后继网格提前启动的提示. 调度时机由运行时决定.
  - 生产者提前发出信号. 后继使用 CUDA 的依赖同步, 并逐个核对一个 warp 的输出.
  - 先修 无

- [ ] [wait_on_dependent_grids · 在消费数据前等待依赖网格](wait_on_dependent_grids.cu)
  - `wait_on_dependent_grids` 允许启用提前启动的后继网格在访问全局数据前等待前驱完成.
  - 后继先算 lane 对应的偏移, 然后等待依赖网格再读取生产者写入的 32 个值.
  - 先修 [launch_dependent_grids.cu](launch_dependent_grids.cu)

- [ ] [device_kernel · 从 CUTLASS Operator 生成 CUDA 入口](device_kernel.cu)
  - `device_kernel` 把 Params 及动态共享内存传给可调用的 Operator.
  - 一个 warp 通过动态共享内存交换数据, 验证传进的 Params 和共享内存可用.
  - 先修 无

- [ ] [KernelHardwareInfo::query_device_max_active_clusters · 查询集群的并发上限](query_device_max_active_clusters.cu)
  - `KernelHardwareInfo::query_device_max_active_clusters` 以集群形状、block 线程数和内核入口查询同一设备上可并存的最大集群数。
  - 用同一个单 warp 内核查询一块和两块组成的集群，核对结果均为正且双块集群的上限不超过单块集群。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_info.cu](kernel_info.cu)

- [ ] [KernelHardwareInfo::make_kernel_hardware_info · 按内核配置组装硬件信息](make_kernel_hardware_info.cu)
  - `KernelHardwareInfo::make_kernel_hardware_info` 按当前设备和内核的 cluster 配置构造硬件信息。传入零时查询对应的 SM 数或集群占用上限。
  - 核对自动查询得到的 SM 数和正数集群上限，再传入明确计数并核对返回值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [query_device_max_active_clusters.cu](query_device_max_active_clusters.cu), [device_kernel.cu](device_kernel.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [cutlass::Kernel · 将经典 CUTLASS Operator 包装成 CUDA 入口](classic_kernel.cu)
  - `cutlass::Kernel` 以 Operator::Params 接收启动参数，并把动态共享内存交给 Operator 的调用运算符。
  - 传入基值并分配一个 warp 的 SharedStorage，核对各 lane 经共享内存交换的 32 个结果。
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_kernel.cu](device_kernel.cu)

- [ ] [cutlass::kernel_launch · 用主机包装器提交 CUTLASS operator](kernel_launch.cu)
  - `cutlass::kernel_launch` 以网格、线程块、动态共享内存和 stream 提交 device_kernel. 由参数决定是否启用程序化依赖启动.
  - 在同一非默认 stream 分别运行两种启动方式. 核对 operator 收到的参数和动态共享内存均有效.
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_kernel.cu](device_kernel.cu)

- [ ] [cutlass::debug::dump_fragment · 打印选定线程的寄存器片段](dump_fragment.cu)
  - `cutlass::debug::dump_fragment` 用线程数量、元素上限和步长选择参与打印的片段元素。函数内部有块同步，整个 CTA 都要进入。
  - 一个 warp 共同调用。日志包含 lane 0 和 lane 1 的第 0、第 2 个元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../numeric/array.cpp)

- [ ] [cutlass::debug::dump_shmem · 按步长打印共享内存](dump_shmem.cu)
  - `cutlass::debug::dump_shmem` 以共享缓冲区的起始地址和元素数选择要打印的行。固定版本读取整行 128 字节，缓冲区须覆盖整行。
  - 一个 warp 写入 32 个整数。打印日志按步长 2 显示 1 到 31 之间的奇数。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [cutlass::Kernel2 · 调用算子的静态设备入口](kernel2.cu)
  - `cutlass::Kernel2` 将启动参数和动态共享内存包装成算子的 Params 与 SharedStorage, 再调用静态 invoke.
  - 用一个 warp 写共享内存, 同步后按相邻 lane 读取, 核对静态 invoke 收到的参数与共享存储.
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_kernel.cu](device_kernel.cu)

- [ ] [IsGdcGloballyEnabled · 查询当前设备编译是否开启 GDC](is_gdc_globally_enabled.cu)
  - `IsGdcGloballyEnabled` 查询当前设备编译是否开启 GDC
  - 针对 sm_90a 在设备编译通道开启 GDC，运行时核对设备结果，同时核对主机编译通道的值。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [device_memory::copy_to_host · 用裸指针复制到主机](device_memory_copy_to_host.cu)
  - `device_memory::copy_to_host` 用裸指针复制到主机
  - 显式给出设备起始地址和元素数，把数组中间一段写到主机且保留两端的哨兵。
  - 先修 [device_allocation.cu](device_allocation.cu)

- [ ] [DeviceAllocation::copy_from_host · 把主机数据装入设备分配](device_allocation_copy_from_host.cu)
  - `DeviceAllocation::copy_from_host` 把主机数据装入设备分配
  - 省略计数时复制整个分配。传入计数时只更新设备缓冲的前缀，末尾保持原值。
  - 用设备指针数组构造分组 GEMM 常见的指针表，读回核对指针值和顺序。
  - 先修 [device_allocation.cu](device_allocation.cu), [device_memory_copy_to_host.cu](device_memory_copy_to_host.cu)

- [ ] [cutlass::device_memory::copy_to_device · 按元素复制到设备地址](device_memory_copy_to_device.cu)
  - `cutlass::device_memory::copy_to_device` 由主机指针向设备指针复制元素。
  - 显式给出两个元素时，更新从目标偏移 1 开始的区间。省略计数时，单独更新一个元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_allocation_copy_from_host.cu](device_allocation_copy_from_host.cu), [device_memory_copy_to_host.cu](device_memory_copy_to_host.cu)

- [ ] [DeviceAllocation::copy_to_host · 从设备分配取回主机数据](device_allocation_copy_to_host.cu)
  - `DeviceAllocation::copy_to_host` 从设备分配取回主机数据
  - 比较整个分配和指定元素数两种读回形式，检查部分读回保留主机缓冲的末尾。
  - 先修 [device_allocation_copy_from_host.cu](device_allocation_copy_from_host.cu)

- [ ] [DeviceAllocation::copy_from_device · 从另一个设备地址复制](device_allocation_copy_from_device.cu)
  - `DeviceAllocation::copy_from_device` 从另一个设备地址复制
  - 复制源设备数组中间的两个元素到目标前缀，保留目标最后一个元素。
  - 先修 [device_allocation_copy_to_host.cu](device_allocation_copy_to_host.cu)
