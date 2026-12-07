# verl 的 TransferQueue 访问方式与性能约束

核对对象：verl 主线提交
[`b75dd5f03e3292ea4c719f63aa7dc0146ab34a37`](https://github.com/verl-project/verl/tree/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37)，
读取日期 2026-12-07。以下为源码分析，不是 verl 端到端性能或兼容性验收。
本次只整理调用方式与后续要求，没有修改实现、测试负载或重新提交性能任务。

用户确认的部署是：客户端长驻，批大小、shape 和访问目标会变化；多个节点既可能
承载存储，也可能承载客户端。不能假定一个固定 writer/reader 只访问一个远端服务。

## 进程、元数据和数据的关系

`TaskRunnerV1.run()` 调用 `tq.init(config.transfer_queue)`；rollout worker 和
verl 的 streaming dataloader actor 在构造时分别调用 `tq.init()`。训练 worker 的
`tqbridge` 在进程第一次处理 TQ 元数据时初始化，随后复用进程内客户端。
因此初始化粒度是进程，不是 key、样本或每个训练 step。

主要控制流传递 `KVBatchMeta` / `BatchMeta`。worker bridge 将元数据转换为
`TensorDict` 后执行计算，再按需要写回输出字段。controller 侧仍存在 reward、
advantage、统计等明确的 payload GET/PUT，不能将整个 trainer 描述成从不接触数据。

来源：[入口初始化](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/trainer/main_ppo.py#L166)、
[rollout 初始化](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/trainer/ppo/v1/agent_loop_tq.py#L55)、
[worker bridge](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/utils/misc/transferqueue_utils.py#L178)。

## 源码中实际存在的访问场景

| 场景 | 调用与数据 | 对 backend 的要求 |
|---|---|---|
| prompt / session 状态 | `kv_batch_put`、`async_kv_put` 写 tags，`kv_list` 轮询；部分模式也保存 prompt 字段 | 区分无 payload 的控制操作与数据吞吐；关注延迟和请求数 |
| rollout 生产轨迹 | 每个 prompt 启动异步任务，session 完成后 `async_kv_batch_put` 一条或多条轨迹 | 多生产者、大小不一的批次、乱序完成和背压 |
| 训练 worker 获取批次 | 元数据按 DP 分发；bridge 调用 `async_get_data`，计算后 `async_put` 输出字段 | 同一进程访问不同存储节点；路由、连接和预算跨请求复用 |
| 分阶段读取与回写 | old log-prob、reference、values、advantage、reward 等阶段读取所需字段并增加／更新字段 | 同一 key 的字段集合与版本会变化；不能把旧布局或结果当作永久缓存 |
| 筛选、重排与补齐 | DAPO 仅读取筛选字段；按序列长度重排元数据；不足整除时读取一个模板并写 padding 样本 | 字段投影、少量随机读、不连续行、不同 batch 大小与结果顺序 |
| 异步训练 | 后台保持 rollout 水位，独立资源模式持续生产并消费；train/val 分区分别管理 | 同时存在 PUT、GET、状态轮询、清理；不能只考虑互不重叠的大请求 |
| 生命周期与恢复 | 完成训练后 `kv_clear`；异步 dataloader 调用 `save_checkpoint` / `load_checkpoint` | 及时回收、持有中读取的安全性、恢复后重新初始化资源 |

具体来源：

- [轨迹生产](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/trainer/ppo/v1/agent_loop_tq.py#L206)：写入 token、mask、position、奖励及多模态处理结果；显式移除 raw image/video 字段。不能将它简化为固定大小的 dense Tensor，也不能据此称所有原始图像／视频都经过 TQ。
- [prompt 注册与元数据轮询](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/trainer/ppo/v1/streaming_dataloader.py#L533)、[DAPO 字段读取](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/trainer/ppo/v1/streaming_dataloader.py#L604)。
- [PPO 阶段顺序](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/trainer/ppo/v1/trainer_base.py#L612)、[reward 读取和写回](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/trainer/ppo/v1/trainer_base.py#L1490)、[重排与 old log-prob](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/trainer/ppo/v1/trainer_base.py#L1569)。
- [补齐样本](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/trainer/ppo/padding_utils.py#L154)、[训练后清理](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/trainer/ppo/v1/trainer_base.py#L491)、[异步保存与恢复](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/trainer/ppo/v1/streaming_dataloader.py#L870)。

## 三种训练模式与两个容易混淆的边界

| 模式 | 调度特征 | 对访问模式的含义 |
|---|---|---|
| `sync` | 按需启动 rollout，准备足够样本后执行训练阶段 | 阶段内仍可多 worker 并发，阶段间存在突发与停顿 |
| `colocate_async` | 共享 GPU 池，后台水位管理和 partial rollout，生成／训练按调度切换 | 数据跨阶段驻留；不能假定每次切换都重新建立 TQ 客户端 |
| `separate_async` | 独立 rollout 资源持续生成，训练分 local update 消费 | 持续多生产者、多消费者；可选 hybrid switch 又增加资源调度变化 |

[模式说明](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/docs/advance/v1_async_trainer.md)。

第一，verl 的 `StreamingDataloader` 是应用自己的 Ray actor，这条路径主要调用
TQ KV 接口；不能仅凭类名认定它使用了 TQ 的 `StreamingDataLoader`。默认选择策略
按 prompt 的 step 排序，另有自定义 hook；源码没有证明全部访问是均匀随机。
用户描述的随机性应理解为生产流和调度导致的可变访问，不能擅自替换成均匀随机模型。

第二，worker bridge 先取得分给该 worker 的数据，再由
[`train_mini_batch`](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/workers/engine_workers.py#L282)
在本地构建 iterator、划分 mini-batch 并执行多个 epoch。不能把每个内层 mini-batch
都计成一次 TQ GET。[`BatchData.chunk`](https://github.com/verl-project/verl/blob/b75dd5f03e3292ea4c719f63aa7dc0146ab34a37/verl/protocol.py#L1232)
还会提前将 KV 元数据转换为 BatchMeta，以减少各 rank 重复访问 controller。

## 对当前 Rust backend 的具体影响

1. **连接复用按进程和目标维护。** 首次访问未连接目标、进程重建和连接失效会产生冷成本；
   更换 key 本身不应重建 UCX context。ready 可以前置连接准备，但不能预知每次 payload
   的大小、布局，也不能消除每次必要的数据复制和输出回收。
2. **访问节点增加时要共享有界资源。** 当前 `NativePayloadTransfer` 按物理 endpoint
   创建独立 `Client`；其 UCX context、copy executor、缓存和 chunk budget 仍相互独立，
   随访问目标增加可能重复持有资源。已有单个 native Client 的多 peer 共享能力，
   尚未等同于集成适配层已统一这些预算。修复时要保持 SimpleStorage 的 SU 路由，不能
   直接换成另一套 key hash 来换取共享。
3. **不能无界预建访问矩阵。** 多个进程访问多个存储节点时，每个目标仍需连接状态。
   当前每客户端可规划 8 个连接，服务端默认 64 个连接槽；ready 还会占用空闲槽。
   应核算实际进程数、目标数和总体额度，不能以每条路径都预建满池代替通用设计。
4. **布局和地址复用不能绑定固定 shape。** 同节点换 key 可以复用连接及容量适合的
   缓冲区；batch 大小、字段和变长序列改变时，仍要重新解析正确布局。不能跳过版本
   校验、字段投影、任意行顺序或可写输出语义来追求热态吞吐。
5. **同时覆盖低层与高层 API。** 当前性能用例计时的是 `kv_batch_put/get`；verl worker
   bridge 直接使用 `async_get_data/async_put`，并有 KV↔BatchMeta 转换。应沿两类入口
   核对成本，不能声称当前四轮已覆盖整个训练调用链。
6. **布局重排不全在 backend 内。** bridge 会规范化 mRoPE `position_ids` 的 jagged 轴，
   reward 等阶段还会做 padded/nested 转换。这些都可能影响真实训练时间；应分别归因，
   不能用 native 数据传输成绩代替完整训练收益。

集成侧依据：[endpoint 客户端](../transfer_queue/rust/storage.py)、
[客户端默认资源](../transfer_queue/rust/client.py)、
[SU 路由与字段读取](../transfer_queue/storage/managers/simple_storage_manager.py)。
这里只列发现和设计要求，尚未提交多目标资源共享修复。

## 当前性能数字的适用范围

固定用例保持普通 medium、16 SU、双节点全远端、独立 writer/reader、四轮包含首轮与
完整输出释放。它重复使用同一输入、key、shape 和客户端，但每轮清空后重新写入，
每次 GET 都重新传输和生成输出。最新均值 PUT / GET / E2E 为
86.14 / 99.40 / 92.06 Gb/s，详见[完整记录](2026-12-07-copy-task-boundaries.md)。

随机访问不能直接按每轮冷启动估计为 40+ Gb/s；同样不能用后续固定负载的
107–121 Gb/s GET 保证可变负载。当前尚缺多客户端跨多个物理存储节点、变化 batch
与 shape、字段读改写交织时的性能证据。大请求应看完整 PUT/GET 秒数与有效 Gb/s；
小数据／状态请求更应看延迟分布与请求率；另需观测连接、注册、缓存及在途资源峰值。

这些是后续通用性验证范围，不改变或取代当前 PUT、GET 各 200 Gb/s 的冻结基准。
本次没有额外运行随机访问性能测试，也没有将未经测量的复用收益计入结果。
