# CANN-HCCL 项目结构文档

## 1. 项目概述

**CANN-HCCL** (Huawei Collective Communication Library) 是基于昇腾AI处理器的高性能集合通信库，提供单机多卡以及多机多卡间的数据并行、模型并行集合通信方案。

### 1.1 架构层次

项目分为三个主要层次：

1. **通信框架层** (`framework/`): 负责通信域管理、通信算子的业务串联、算法选择、资源申请和任务下发
2. **通信算法层** (`algorithm/`): 提供特定集合通信操作的资源计算和通信任务编排
3. **通信平台层**: 提供NPU之上与集合通信关联的资源抽象和维测能力（本仓库不包含）

### 1.2 支持的集合通信操作

- **AllReduce**: 全归约操作
- **AllGather / AllGatherV**: 全收集操作
- **Broadcast**: 广播操作
- **Reduce / ReduceScatter / ReduceScatterV**: 归约操作
- **Scatter**: 分散操作
- **AlltoAll / AlltoAllV**: 全对全操作
- **Send / Recv / BatchSendRecv**: 点对点通信

### 1.3 支持的算法

- **Mesh**: Server内通信算法
- **Ring**: 基于环结构的通信算法
- **RHD** (Recursive Halving-Doubling): 递归二分和倍增算法
- **PairWise**: 逐对通信算法
- **Star**: 星型拓扑算法
- **NHR** (Nonuniform Hierarchical Ring): 非均衡层次环算法
- **NB** (Nonuniform Bruck): 非均匀数据块通信算法
- **AHC** (Asymmetric Hierarchical Concatenate): 层次化集合通信算法
- **Pipeline**: 流水线并行算法

---

## 2. 目录结构

```
cann-hccl/
├── inc/                          # 对外头文件
│   └── hccl/
│       ├── hccl.h               # 主要API接口
│       └── hccl_types.h         # 类型定义
├── src/                          # 源代码
│   └── domain/
│       └── collective_communication/
│           ├── algorithm/       # 通信算法模块
│           ├── framework/       # 通信框架模块
│           └── common/          # 公共模块
├── cmake/                        # CMake构建配置
├── docs/                         # 文档
├── test/                         # 测试代码
├── build.sh                      # 编译脚本
└── CMakeLists.txt               # 根CMake配置
```

### 2.1 算法模块 (`src/domain/collective_communication/algorithm/`)

#### 2.1.1 基础组件 (`base/`)

**`base/alg_template/`**: 算法模板实现

- **功能**: 提供各种集合通信操作的算法模板
- **子目录**:
  - `temp_all_reduce/`: AllReduce算法模板（Ring, Mesh, RHD, NHR, NB, AHC等）
  - `temp_all_gather/`: AllGather算法模板
  - `temp_reduce_scatter/`: ReduceScatter算法模板
  - `temp_broadcast/`: Broadcast算法模板
  - `temp_reduce/`: Reduce算法模板
  - `temp_scatter/`: Scatter算法模板
  - `temp_alltoall/`: AlltoAll算法模板
  - `temp_alltoallv/`: AlltoAllV算法模板
  - `temp_send_recv/`: Send/Recv算法模板
  - `component/`: 算法组件（Reducer, Sender等）
- **关键类**:
  - `AlgTemplateBase`: 算法模板基类
  - `RecursiveHalvingDoublingBase`: RHD算法基类
  - `NonuniformHierarchicalRingBase`: NHR算法基类
  - `NonuniformBruckBase`: NB算法基类
  - `AsymmetricHierarchicalConcatenateBase`: AHC算法基类

**`base/alg_aiv_template/`**: AIV (AI Vector) 算法模板

- **功能**: 支持向量化操作的算法实现

**`base/communicator/`**: 通信器实现

- **功能**: 提供不同拓扑结构的通信器实现
- **关键类**:
  - `CommBase`: 通信器基类
  - `CommRing`: Ring拓扑通信器
  - `CommMesh`: Mesh拓扑通信器
  - `CommP2P`: 点对点通信器
  - `CommStar`: Star拓扑通信器
  - `CommHalvingDoubling`: RHD通信器

**`base/inc/`**: 基础头文件

- **功能**: 提供算法模块的基础类型定义和接口

**`base/mc2_handler/`**: MC2处理器

- **功能**: 处理MC2相关的通信逻辑

#### 2.1.2 实现层 (`impl/`)

**`impl/coll_executor/`**: 集合通信执行器

- **功能**: 实现各种集合通信操作的执行逻辑
- **子目录**:
  - `coll_all_reduce/`: AllReduce执行器（多种实现：Ring, Mesh, DoubleRing等）
  - `coll_all_gather/`: AllGather执行器
  - `coll_all_gather_v/`: AllGatherV执行器
  - `coll_reduce_scatter/`: ReduceScatter执行器
  - `coll_reduce_scatter_v/`: ReduceScatterV执行器
  - `coll_broadcast/`: Broadcast执行器
  - `coll_reduce/`: Reduce执行器
  - `coll_scatter/`: Scatter执行器
  - `coll_all_to_all/`: AlltoAll执行器
  - `coll_send_receive/`: Send/Recv执行器
  - `registry/`: 执行器注册表
- **关键类**:
  - `CollExecutorBase`: 执行器基类
  - `CollNativeExecutorBase`: 原生执行器基类
  - `CollCommExecutor`: 通信执行器基类
  - `CollAllReduceExecutor`: AllReduce执行器基类
  - `CollAllGatherExecutor`: AllGather执行器基类

**`impl/operator/`**: 操作符实现

- **功能**: 提供集合通信操作的封装

**`impl/resource_manager/`**: 资源管理器

- **功能**: 管理通信所需的资源（缓冲区、流、socket等）
- **关键类**:
  - `CclBufferManager`: CCL缓冲区管理器
  - `StreamActiveManager`: 流激活管理器
  - `WorkspaceMem`: 工作空间内存管理
  - `OpBaseStreamManager`: 操作基类流管理器
  - `OffloadStreamManager`: 卸载流管理器
  - `HcclSocketManager`: Socket管理器
  - `QueueNotifyManager`: 队列通知管理器

**`impl/task/`**: 任务管理

- **功能**: 管理并行任务的加载和执行
- **关键类**:
  - `TaskLoader`: 任务加载器
  - `ParallelTaskLoader`: 并行任务加载器

**`impl/alg_configurator.*`**: 算法配置器

- **功能**: 根据拓扑和参数选择最优算法

**`impl/topo_matcher.*`**: 拓扑匹配器

- **功能**: 匹配通信拓扑结构

**`impl/hccl_alg.*`**: 算法主入口

- **功能**: 算法模块的主接口实现

**`impl/hccl_aiv.*`**: AIV接口

- **功能**: AIV相关接口实现

#### 2.1.3 公共接口 (`pub_inc/`)

- `hccl_alg.h`: 算法模块公共接口
- `coll_alg_operator.h`: 集合通信算法操作符
- `coll_alg_param.h`: 算法参数定义
- `op_context.h`: 操作上下文
- `alg_env_config.h`: 算法环境配置
- `threadManage.h`: 线程管理

### 2.2 框架模块 (`src/domain/collective_communication/framework/`)

#### 2.2.1 通信器 (`communicator/`)

**`communicator/hccl_comm.*`**: 通信器主类

- **功能**: 通信域的管理和初始化

**`communicator/comm_config.*`**: 通信配置

- **功能**: 通信域的配置管理

**`communicator/impl/`**: 通信器实现

- **关键类**:
  - `HcclCommunicator`: 通信器核心实现
  - `HcclCommunicatorAttrs`: 通信器属性
  - `TransportManager`: 传输管理器
  - `PreemptPortManager`: 抢占端口管理器
  - `ZeroCopyMemoryAgent`: 零拷贝内存代理
  - `IHcclOneSidedService`: 单边服务接口
  - `HcclOneSidedService`: 单边服务实现

#### 2.2.2 操作基类 (`op_base/`)

**`op_base/src/op_base.cc`**: 操作基类实现

- **功能**: 提供所有集合通信操作的统一入口
- **关键函数**:
  - `HcclAllReduce`: AllReduce操作入口
  - `HcclAllGather`: AllGather操作入口
  - `HcclBroadcast`: Broadcast操作入口
  - `HcclReduceScatter`: ReduceScatter操作入口
  - 等等

#### 2.2.3 设备层 (`device/`)

**`device/framework/`**: 设备框架

- **功能**: 设备端通信框架实现
- **关键类**:
  - `AicpuCommunicator`: AICPU通信器
  - `AicpuZeroCopyExchanger`: AICPU零拷贝交换器
  - `AicpuShareDataManager`: AICPU共享数据管理器

**`device/algorithm/`**: 设备算法

- **功能**: 设备端算法实现

**`device/debug/`**: 设备调试

- **功能**: 设备端调试和性能分析

#### 2.2.4 公共组件 (`common/`)

**`common/src/topo/`**: 拓扑信息处理

- **功能**: 解析和管理通信拓扑信息
- **关键类**:
  - `TopoInfoParse`: 拓扑信息解析器
  - `TopoInfoDetect`: 拓扑信息检测器
  - `TopoInfoExchangeServer`: 拓扑信息交换服务器
  - `TopoInfoExchangeAgent`: 拓扑信息交换代理

**`common/src/config/`**: 配置管理

- **功能**: 环境配置和参数管理

**`common/src/task/`**: 任务管理

- **功能**: 回调任务和线程管理
- **关键类**:
  - `CallbackThreadManager`: 回调线程管理器
  - `HcclCallbackTask`: HCCL回调任务

**`common/src/thread/`**: 线程管理

- **功能**: 线程守护和管理

**`common/src/onesided_memory_management/`**: 单边内存管理

- **功能**: 全局内存管理
- **关键类**:
  - `GlobalMemManager`: 全局内存管理器
  - `GlobalMemRecord`: 全局内存记录

**`common/src/h2d_dto/`**: Host到Device数据传输对象

- **功能**: 主机和设备间的数据传输

**`common/src/mgr/`**: 管理器

- **功能**: 各种资源管理器

#### 2.2.5 集群维护 (`cluster_maintenance/`)

**`cluster_maintenance/health/`**: 健康检查

- **功能**: 集群健康状态监控
- **关键类**:
  - `Heartbeat`: 心跳检测

**`cluster_maintenance/detect/`**: 异常检测

- **功能**: 连接异常检测
- **关键类**:
  - `DetectConnectAnomalies`: 连接异常检测器

**`cluster_maintenance/recovery/`**: 恢复机制

- **功能**: 操作重试和恢复
- **关键类**:
  - `OperatorRetry`: 操作重试管理器

#### 2.2.6 其他组件

**`hcom/`**: HCOM通信接口

- **功能**: 提供HCOM通信接口封装

**`nslbdp/`**: NSLBDP相关

- **功能**: NSLBDP协议实现

**`inc/`**: 框架公共头文件

- `hccl_comm_pub.h`: 通信器公共接口
- `comm.h`: 通信相关定义
- `topoinfo_struct.h`: 拓扑信息结构
- `comm_config_pub.h`: 通信配置公共接口

### 2.3 公共模块 (`src/domain/collective_communication/common/`)

**`common/debug/`**: 调试和性能分析

- **功能**: 提供调试和性能分析功能
- **子目录**:
  - `profiling/`: 性能分析
  - `config/`: 配置日志

**`common/health/`**: 健康检查

- **功能**: 提供健康检查功能
- **关键类**:
  - `RankConsistencyChecker`: Rank一致性检查器
  - `CalcCrc`: CRC计算

**`common/stream/`**: 流管理

- **功能**: 提供流工具函数
- **关键类**:
  - `StreamUtils`: 流工具类

---

## 3. 命名空间

### 3.1 主要命名空间

**`namespace hccl`**: 主要命名空间

- **范围**: 整个HCCL库的核心代码
- **用途**: 包含所有HCCL相关的类、函数和类型定义

**`namespace dfx`**: 调试和性能分析命名空间

- **范围**: 设备端调试和性能分析相关代码
- **用途**: 性能分析、错误报告等

**`namespace dfx_tracer`**: 追踪器命名空间

- **范围**: 执行器追踪相关代码

### 3.2 命名空间使用示例

```cpp
namespace hccl {
    class HcclCommunicator { ... };
    class CollExecutorBase { ... };
    class CommBase { ... };
}
```

---

## 4. 主要类和功能

### 4.1 通信框架层

#### 4.1.1 `hcclComm` (框架/inc/hccl_comm_pub.h)

- **功能**: 通信域的核心管理类
- **职责**:
  - 通信域的初始化和销毁
  - 子通信域的创建
  - 通信域状态管理
- **依赖**: `HcclCommunicator`

#### 4.1.2 `HcclCommunicator` (框架/communicator/impl/hccl_communicator.h)

- **功能**: 通信器的核心实现
- **职责**:
  - 通信资源管理
  - 算法选择
  - 操作执行
  - 拓扑信息管理
- **依赖**: 
  - `CollAlgOperator`
  - `TransportManager`
  - `TopoMatcher`

#### 4.1.3 `OpBase` (框架/op_base/src/op_base.cc)

- **功能**: 所有集合通信操作的统一入口
- **职责**:
  - 参数校验
  - 调用通信器执行操作
  - 错误处理
- **依赖**: `hcclComm`

### 4.2 算法层

#### 4.2.1 `CollExecutorBase` (算法/impl/coll_executor/coll_executor_base.h)

- **功能**: 集合通信执行器基类
- **职责**:
  - 资源计算接口
  - 算法编排接口
  - 算法类型管理
- **子类**:
  - `CollNativeExecutorBase`
  - `CollCommExecutor`

#### 4.2.2 `CollCommExecutor` (算法/impl/coll_executor/coll_comm_executor.h)

- **功能**: 通信执行器基类
- **职责**:
  - 多Ring操作支持
  - 通信资源管理
- **子类**:
  - `CollAllReduceExecutor`
  - `CollAllGatherExecutor`
  - `CollBroadcastExecutor`
  - 等等

#### 4.2.3 `CollAllReduceExecutor` (算法/impl/coll_executor/coll_all_reduce/coll_all_reduce_executor.h)

- **功能**: AllReduce操作执行器
- **职责**:
  - AllReduce算法编排
  - 数据切分
  - Loop执行管理
- **子类**:
  - `CollAllReduceCommExecutor`
  - `CollAllReduceRingExecutor`
  - `CollAllReduceMeshExecutor`
  - 等等

#### 4.2.4 `AlgTemplateBase` (算法/base/alg_template/alg_template_base.h)

- **功能**: 算法模板基类
- **职责**:
  - 定义算法执行接口
  - 提供算法通用功能
- **子类**: 各种具体算法实现（Ring, Mesh, RHD等）

#### 4.2.5 `CommBase` (算法/base/inc/comm_base_pub.h)

- **功能**: 通信器基类
- **职责**:
  - 通信域信息管理
  - 传输信息管理
  - Rank信息管理
- **子类**:
  - `CommRing`
  - `CommMesh`
  - `CommP2P`
  - `CommStar`
  - `CommHalvingDoubling`

#### 4.2.6 `AlgConfigurator` (算法/impl/alg_configurator.h)

- **功能**: 算法配置器
- **职责**:
  - 根据拓扑和参数选择最优算法
  - 算法类型配置
- **依赖**: `TopoMatcher`

#### 4.2.7 `TopoMatcher` (算法/impl/topo_matcher.h)

- **功能**: 拓扑匹配器
- **职责**:
  - 匹配通信拓扑结构
  - 提供拓扑信息查询接口

### 4.3 资源管理

#### 4.3.1 `CclBufferManager` (算法/impl/resource_manager/ccl_buffer_manager.h)

- **功能**: CCL缓冲区管理器
- **职责**: 管理通信缓冲区

#### 4.3.2 `TransportManager` (框架/communicator/impl/resource_manager/transport_manager.h)

- **功能**: 传输管理器
- **职责**: 管理网络传输资源

#### 4.3.3 `StreamActiveManager` (算法/impl/resource_manager/stream_active_manager.h)

- **功能**: 流激活管理器
- **职责**: 管理计算流的激活状态

### 4.4 拓扑管理

#### 4.4.1 `TopoInfoParse` (框架/common/src/topo/topoinfo_parse.h)

- **功能**: 拓扑信息解析器
- **职责**: 解析rank table等拓扑配置文件

#### 4.4.2 `TopoInfoDetect` (框架/common/src/topo/topoinfo_detect.h)

- **功能**: 拓扑信息检测器
- **职责**: 检测和验证拓扑信息

---

## 5. 依赖关系

### 5.1 模块依赖关系

```
用户API (inc/hccl/hccl.h)
    ↓
框架层 (framework/)
    ├── op_base/          # 操作入口
    ├── communicator/     # 通信器管理
    │   └── impl/         # 通信器实现
    └── common/           # 公共组件
        ↓
算法层 (algorithm/)
    ├── impl/
    │   ├── coll_executor/    # 执行器
    │   ├── operator/         # 操作符
    │   ├── resource_manager/ # 资源管理
    │   └── alg_configurator/ # 算法配置
    └── base/
        ├── alg_template/     # 算法模板
        └── communicator/      # 通信器实现
```

### 5.2 类依赖关系

#### 5.2.1 执行流程依赖

```
HcclAllReduce (op_base)
    ↓
hcclComm::AllReduce
    ↓
HcclCommunicator::HcclSelectAlg
    ↓
CollAlgOperator::Orchestrate
    ↓
CollAllReduceExecutor::Orchestrate
    ↓
AlgTemplateBase::Run (具体算法模板)
```

#### 5.2.2 资源管理依赖

```
HcclCommunicator
    ├── TransportManager (传输管理)
    ├── CclBufferManager (缓冲区管理)
    ├── StreamActiveManager (流管理)
    └── TopoMatcher (拓扑匹配)
```

#### 5.2.3 算法选择依赖

```
AlgConfigurator
    ├── TopoMatcher (拓扑信息)
    ├── AlgEnvConfig (环境配置)
    └── HcclAlgoAttr (算法属性)
```

### 5.3 外部依赖

#### 5.3.1 CANN依赖

- `acl/acl.h`: ACL运行时接口
- `acl/acl_rt.h`: ACL运行时接口
- `ascendcl`: AscendCL库
- `hccl_plf`: HCCL平台层库

#### 5.3.2 系统依赖

- `pthread`: 线程库
- `rt`: 实时库
- `dl`: 动态链接库

#### 5.3.3 第三方依赖

- `nlohmann/json`: JSON解析库
- `c_sec`: 安全库
- `slog`: 日志库
- `mmpa`: 内存管理库

---

## 6. 编译和构建

### 6.1 构建系统

- **CMake**: 使用CMake 3.16.0+
- **编译器**: GCC 7.3.0+
- **C++标准**: C++14

### 6.2 主要构建目标

1. **hccl**: 主库（框架层）
2. **hccl_alg**: 算法库
3. **ccl_kernel**: 内核库（可选，用于KERNEL_MODE）

### 6.3 构建流程

```bash
bash build.sh --nlohmann_path ${JSON头文件所在目录的绝对路径}
```

---

## 7. 关键接口

### 7.1 用户API (inc/hccl/hccl.h)

#### 7.1.1 通信域管理

- `HcclCommInitClusterInfo`: 使用集群信息初始化
- `HcclCommInitRootInfo`: 使用Root信息初始化
- `HcclCommDestroy`: 销毁通信域
- `HcclGetRankSize`: 获取Rank数量
- `HcclGetRankId`: 获取Rank ID

#### 7.1.2 集合通信操作

- `HcclAllReduce`: AllReduce操作
- `HcclAllGather`: AllGather操作
- `HcclBroadcast`: Broadcast操作
- `HcclReduceScatter`: ReduceScatter操作
- `HcclReduce`: Reduce操作
- `HcclScatter`: Scatter操作
- `HcclAlltoAll`: AlltoAll操作
- `HcclAlltoAllV`: AlltoAllV操作
- `HcclSend`: Send操作
- `HcclRecv`: Recv操作
- `HcclBatchSendRecv`: 批量Send/Recv操作
- `HcclBarrier`: Barrier操作

### 7.2 内部接口

#### 7.2.1 算法接口 (algorithm/pub_inc/)

- `HcclAlg`: 算法模块主接口
- `CollAlgOperator`: 集合通信算法操作符
- `AlgConfigurator`: 算法配置器

#### 7.2.2 框架接口 (framework/inc/)

- `hcclComm`: 通信域类
- `HcclCommunicator`: 通信器类

---

## 8. 数据流

### 8.1 操作执行流程

```
用户调用 HcclAllReduce
    ↓
op_base::HcclAllReduce (参数校验)
    ↓
hcclComm::AllReduce
    ↓
HcclCommunicator::HcclSelectAlg (算法选择)
    ↓
CollAlgOperator::Orchestrate (算法编排)
    ↓
CollAllReduceExecutor::Orchestrate (执行器编排)
    ↓
AlgTemplateBase::Run (算法模板执行)
    ↓
CommBase::Execute (通信器执行)
    ↓
Transport层执行实际通信
```

### 8.2 资源申请流程

```
CollExecutorBase::CalcResRequest
    ↓
计算所需资源（缓冲区、流等）
    ↓
AlgResourceRequest
    ↓
HcclCommunicator::AllocResource
    ↓
ResourceManager分配资源
    ↓
AlgResourceResponse
```

---

## 9. 扩展点

### 9.1 添加新算法

1. 在 `algorithm/base/alg_template/temp_xxx/` 创建算法模板
2. 继承 `AlgTemplateBase` 实现算法逻辑
3. 在 `algorithm/impl/coll_executor/coll_xxx/` 创建执行器
4. 继承对应的Executor基类
5. 在注册表中注册新算法

### 9.2 添加新操作

1. 在 `inc/hccl/hccl.h` 添加API声明
2. 在 `framework/op_base/src/op_base.cc` 实现操作入口
3. 在 `algorithm/impl/coll_executor/` 创建执行器目录
4. 实现执行器类
5. 在注册表中注册

---

## 10. 总结

CANN-HCCL项目采用分层架构设计：

1. **框架层**负责通信域管理、操作入口和资源协调
2. **算法层**负责算法选择、编排和执行
3. **公共模块**提供通用功能支持

项目通过模块化设计实现了：

- 多种集合通信操作的支持
- 多种算法模板的可插拔
- 灵活的资源配置和管理
- 良好的扩展性

---

**文档生成时间**: 2025年1月
**项目版本**: 基于当前代码库结构分析
