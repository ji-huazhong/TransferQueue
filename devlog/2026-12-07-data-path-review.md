# 完整数据路径复核

后续实现与注册资源约束的更新见[直接读取与最终输出候选](2026-12-07-direct-output.md)。
以下保留审查时的实现与测量结论。

复核运行实现 `c626b33`；`5455040` 仅增加结果记录，运行代码相同。
原条件为普通 Medium、16 SU、双节点全远端、四轮含首轮与完整结果释放。
本次复核使用[最新已完成 E2E](data/2026-12-07-normal-medium-peer-pipeline.json)
及对应源码，没有新增性能测量，也没有修改运行代码或测试条件。

## 当前大块数据路径

```text
PUT：用户 Tensor → 拥有型发送快照 → 网络 → 注册接收窗口 → 独立存储 slab
GET：存储 slab → 注册源窗口 → RDMA → 注册接收窗口 → 最终列 → NumPy/Torch 视图
```

箭头中的网络传输与 CPU 复制不是同一种操作。PUT 的输入快照保证异步发送期间
数据所有权；GET 的最终列保证结果顺序、独立可写及用户保留结果时的稳定性。
两者的语义不能直接删除。窗口到独立存储/输出的 CPU 复制则是当前注册复用策略
引入的中转，不是 RDMA 协议天然要求的额外副本。

以下字节数由 trace 核对，每轮每处都覆盖一次完整 payload；阶段并集相互重叠，
不能相加为 API 耗时，也不能直接当作潜在加速量。

| 复制位置 | 每轮字节 | 第四轮并集秒 | 代码入口 |
| --- | ---: | ---: | --- |
| PUT 用户输入到发送快照 | 8,053,063,680 | 0.3554 | `routing.rs::snapshot_put_sources` / `routing.snapshot_worker` |
| PUT 接收窗口到存储 slab | 8,053,063,680 | 0.6580 | `ucx_receive.rs::CachedWindow::receive` |
| GET 存储 slab 到源窗口 | 8,053,063,680 | 0.3214 | `ucx_rma.rs::export_window` |
| GET 接收窗口到最终列 | 8,053,063,680 | 0.4726 | `ucx_rma.rs` 的接收槽与 `CopyExecutor::scatter` |

一次 GET 的两次 CPU 复制合计搬运 16.106 GB payload，相应逻辑读写量为 32.212 GB；
这不等于实测 DRAM 流量，未计缓存命中、写分配、清零、NIC 读写或页表访问。
PUT 同样存在两次完整 payload 复制。继续把全部关注点放在微秒级 key 解包、布局
计划和 engine 构造上，不足以减少这些持续的大块工作。

## 发现一：注册中转已经成为固定的大结果路径

[`Targets::new`](../rust/transport/ucx_rma.rs) 用 `total > bytes` 选择中转：
`total` 是本组最终列分配的总长度，`bytes` 来自已持有的 Read credit。
超过这个额度就分配两个接收槽，再复制到最终列。该策略有效降低了热轮重复注册，
但同时把完整结果大小、注册策略和在途传输上限绑定到一个判断。
因此 `direct_rma=true` 证明当前使用单边 Read 协议，不证明 NIC 直接写入最终 Tensor。

这三种资源应分别核算：最终输出是用户结果；注册记录哪个 allocation 范围被固定；
在途额度约束未完成操作的 payload。引用原型
[`direct-rma-get.md`](https://github.com/ji-huazhong/tq_rust/blob/bf17900fca021fab7ecb76f3217f1913efcc7888/docs/design/direct-rma-get.md)
第 98–99 行明确分别记账，当前 [backend 文档](../docs/rust_backend.md) 也说明
在途额度不等于总驻留内存上限。这个差异是内部架构选择，不能仅解释为 SU 数变化。

同时，[已有整列注册数据](data/2026-12-07-normal-medium-registration-profile.json)
显示热轮 GET map 并集约 1.58–1.67 秒，完整 GET 约 1.97–2.10 秒。
因此直接删除中转选择、恢复整份结果注册，没有成立的收益证据。
后续候选必须同时交代复制字节、唯一注册范围、底层多内存域注册量、准备与回收，
继续保持当前额度；不能把重新命名预算当作扩大注册范围的授权。

## 发现二：窗口复用没有传递到持久数据的所有权

[`CachedWindow::receive`](../rust/transport/ucx_receive.rs) 在每次 PUT 仍创建新的
独立 slab；注册窗口可复用，但必须把接收字节逐段复制到该 slab 才能交给存储。
GET 反向通过 [`export_window`](../rust/transport/ucx_rma.rs) 再复制回注册窗口。
注册的生命周期围绕中转区，存储 payload 的生命周期围绕另一份分配。

这使 PUT 和 GET 分别优化局部 copy 时，无法消除跨操作重复搬运。整体方向应检查
有界接收段在完成后封存并转移给存储、读取时从不可变存储范围直接导出的可行性，
而不是给现有两层分配再增加一种 memcpy。这里是待验证的所有权改动：持续保留注册
不能超过原资源额度，不能固定全部存储或长期用户结果；未知写失败也不能自动重放。

输出侧同样需要区分所有权和地址：最终结果经 Rust owner → NumPy → Torch 已共享
内存；把仍会覆盖的接收窗口直接交给用户会破坏旧结果。减少一次复制不等于自动
消除新物理页的分配、记账和最终释放。

## 发现三：跨物理 endpoint 的统一执行路径尚未贯通

[`NativePayloadTransfer.__init__`](../transfer_queue/rust/storage.py) 为每个 endpoint
建立独立 Client；每个 Client 都有自己的 native I/O/copy 执行器、缓存和 admission。
多个 endpoint 因而没有共享同一个上层资源账本。

同文件 `get_batch` 仅在所有请求使用同一个 Client 时进入 `execute_batches`。
跨 endpoint 的普通无 parser、无 link 请求进入
[`ReadBatch::execute_into`](../rust/batch_read.rs)：先取得各分区的紧凑结果，再通过
`grant.write` 复制到全局输出。部署拓扑因此会改变复制层数和资源倍数。

这是源码可达的通用性问题，当前单个远端物理服务的测量走统一分支，不能把它当作
本轮 0.64 秒的原因，也没有运行新的跨 endpoint 性能用例。修正应复用 native
已有的多 peer owner 和最终输出授权，并保留 manager 的显式 SU 路由；不能让
native key 哈希重新分配现有 SU，也不能通过给各 endpoint 加预算解决。

## 发现四：首轮与热轮需要不同的关键路径检查

第四轮公开 GET 为 0.640512 秒，其中 API 区间约 0.510483 秒，完整结果释放为
0.127099 秒。布局查询约 4.27 ms，Python decode 约 2.75 ms，跨语言视图约 0.015 ms。
普通无 parser/link 路径由 manager 直接返回 native TensorDict，没有另做一次
Python stack；现有数据不支持把 controller 或 Python 包装当作热轮的主要瓶颈。

首轮 layout/建连并集约 0.775 秒，内含 client context 0.289 秒、worker 0.095 秒；
首次接收 map 另有约 0.193 秒。需要检查实际初始化依赖与资源构造，保持 lazy 和
原首轮计时。重复布局元数据本身只有毫秒级，删 layout RPC 不会自动免除建连。

## 后续候选的取舍依据

1. 先围绕存储段、注册范围、最终输出授权明确一次完整操作的所有权和资源账目，
   选择能减少完整 payload 中转的最小变更。仅减少 RPC/engine 数不再作为主要候选。
2. 同 endpoint 源视图按最终行序组合只能先算布局优化；它没有自动消除冷页创建，
   也没有自动消除双端复制，不应在缺少证据时作为翻倍方案扩展协议。
3. 每个候选继续核对完整四轮 PUT/GET、复制字节及 CPU、map/unmap、最终释放，
   所有权回归覆盖重复 key、乱序/变长/空行、用户保留输出、覆盖/clear 和迟到失败。
   任一方向的成本不能通过异步留到计时外，注册和缓存总量也不能扩张。
4. 多 endpoint 统一属于必须解决的通用性问题，但不以新增性能矩阵替换当前固定的
   16 SU 普通 Medium 四轮；本轮审查没有新增 benchmark 或性能提升结论。

最新四轮平均仍为 PUT 65.80、GET 84.90、E2E 73.96 Gb/s，目标未达到。
