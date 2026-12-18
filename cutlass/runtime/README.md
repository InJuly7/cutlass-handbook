# 运行时状态

检查库提供的状态与运行时参数.

- [ ] [DeviceAllocation - 持有可重置的设备存储](device_allocation.cu)
  - `DeviceAllocation` 为固定元素类型管理 CUDA 设备内存所有权.
  - 在主机创建持有 4 个设备元素的对象, 离开作用域会自动释放; 查询, 重置操作在后续成员实验.
  - 先修 无

- [ ] [DeviceAllocation::get - 取出设备存储地址](device_allocation_get.cu)
  - `DeviceAllocation::get` 取出当前设备分配的原始指针, 不转移所有权.
  - 把原始指针交给 warp kernel 写入 32 个元素, 主机复制并核对.
  - 先修 [device_allocation.cu](device_allocation.cu)

- [ ] [DeviceAllocation::size - 获取分配的元素数量](device_allocation_size.cu)
  - `DeviceAllocation::size` 返回缓冲区的逻辑元素数量.
  - 分别分配 4 个 int 和 8 个 float, size 返回元素数.
  - 先修 [device_allocation.cu](device_allocation.cu)

- [ ] [DeviceAllocation::reset - 替换或释放设备缓冲区](device_allocation_reset.cu)
  - `DeviceAllocation::reset` 传入新大小时重新分配, 省略大小时释放.
  - 从 4 个元素重置到 8 个元素, 再释放并查询空指针, 零大小.
  - 先修 [device_allocation_get.cu](device_allocation_get.cu), [device_allocation_size.cu](device_allocation_size.cu)

- [ ] [KernelHardwareInfo - 保存设备调度信息](kernel_info.cu)
  - `KernelHardwareInfo` 保存传给设备调度器的设备编号和 SM 数量. 提供查询当前设备属性的入口.
  - 默认初始化硬件信息对象, 作为设备调度器的配置参数. 设备编号和 SM 数由后续成员实验分别验证.
  - 先修 无

- [ ] [KernelHardwareInfo::device_id - 记录 GPU 的设备编号](kernel_info_device_id.cu)
  - `KernelHardwareInfo::device_id` 记录 GPU 的设备编号.
  - 记录 GPU 的设备编号, 对照 CUDA runtime 的结果.
  - 先修 [kernel_info.cu](kernel_info.cu)

- [ ] [KernelHardwareInfo::sm_count - 记录当前设备的 SM 数](kernel_info_sm_count.cu)
  - `KernelHardwareInfo::sm_count` 记录当前设备的 SM 数.
  - 记录当前设备的 SM 数, 对照 CUDA runtime 的结果.
  - 先修 [kernel_info.cu](kernel_info.cu)

- [ ] [KernelHardwareInfo::query_device_multiprocessor_count - 读取当前设备的 SM 数量](query_device_multiprocessor_count.cu)
  - `KernelHardwareInfo::query_device_multiprocessor_count` 读取当前设备的 SM 数量.
  - 读取当前设备的 SM 数量, 对照 CUDA runtime 的结果.
  - 先修 [kernel_info.cu](kernel_info.cu)

- [ ] [cutlass::arch::synclog_setup - 准备设备同步日志](synclog_setup.cu)
  - `cutlass::arch::synclog_setup` 启用 CUTLASS_ENABLE_SYNCLOG 后为可见设备分配或清零同步日志缓冲区.
  - 两次初始化保留同一缓冲地址. 模拟已写入一字后再次初始化, 核对写入计数清零.
  - CUDA 目标架构 `sm_90a`
  - NVCC 需要 `-rdc=true` 以链接设备变量.
  - 先修 无

- [ ] [launch_dependent_grids - 在生产者内发出依赖启动信号](launch_dependent_grids.cu)
  - `launch_dependent_grids` 给运行时发出允许后继网格提前启动的提示. 调度时机由运行时决定.
  - 生产者提前发出信号. 后继使用 CUDA 的依赖同步, 并逐个核对一个 warp 的输出.
  - 先修 无

- [ ] [wait_on_dependent_grids - 在消费数据前等待依赖网格](wait_on_dependent_grids.cu)
  - `wait_on_dependent_grids` 允许启用提前启动的后继网格在访问全局数据前等待前驱完成.
  - 后继先算 lane 对应的偏移, 然后等待依赖网格再读取生产者写入的 32 个值.
  - 先修 [launch_dependent_grids.cu](launch_dependent_grids.cu)

- [ ] [device_kernel - 从 CUTLASS Operator 生成 CUDA 入口](device_kernel.cu)
  - `device_kernel` 把 Params 及动态共享内存传给可调用的 Operator.
  - 一个 warp 通过动态共享内存交换数据, 验证传进的 Params 和共享内存可用.
  - 先修 无

- [ ] [cutlass::kernel_launch - 用主机包装器提交 CUTLASS operator](kernel_launch.cu)
  - `cutlass::kernel_launch` 以网格, 线程块, 动态共享内存和 stream 提交 device_kernel. 由参数决定是否启用程序化依赖启动.
  - 在同一非默认 stream 分别运行两种启动方式. 核对 operator 收到的参数和动态共享内存均有效.
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_kernel.cu](device_kernel.cu)
