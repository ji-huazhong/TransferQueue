# 2026-12-06：Rust backend 集成与 Medium 性能定位

当前测量的集成源码为 `f1e2ed6a854803dd6b1330217b018a2a698fcdec`。
**性能复现尚未成功，通用性和稳定性仍需验证。** 本记录中的历史结果、
同节点参考对照和独立诊断分别列出，不能互相替代。
基准条件曾未经对齐就被用于比较，不能据此证明可迁移性；后续遵守
[固定条件与通用性约束](constraints.md)，不通过调整外部条件消除差距。

当前明确门槛：普通和 complex 的 **Medium PUT、GET 各自达到 200 Gb/s**，
双节点全远端、四轮速率平均且包含首轮。E2E 合计与参考倍率单列，不能替代分项门槛。

## 开发进展

| 变更 | 实现与原因 | 对应提交 |
| --- | --- | --- |
| 统一后端入口 | `rust_backend` 配置与 `TQ_RUST_BACKEND` 同时选择 controller 和数据面；环境变量优先，移除旧 controller 开关；保留既有 Rust FIFO sampler 行为 | `bbb4bee` |
| 节点服务与逻辑 SU 分离 | 每节点一个 native 服务，同节点 SU 共享连接；保持逻辑 SU 的路由、容量、更新与 checkpoint 语义 | `bb5172a`、`027efd1` |
| 调整源码结构 | 根目录 Cargo crate，controller 与数据面统一编译，Python 适配集中在 `transfer_queue/rust/` | `d4f0732`、`fac7263` |
| 修复 nested tensor 打包 | 拷贝被选中的行，避免序列化整个 backing storage | `c1cedac` |
| 默认使用 UCX direct RMA | 消除额外启用开关，使 UCX 默认走既有 direct RMA 路径 | `9b1a787` |
| 优化跨行 PUT | 在 native 批次准入范围内生成拥有型快照，支持非连续行选择；路由分组复用输入行视图，减少重复 Python 对象构造 | `709032d`、`e4f3ac4` |
| 修正 GET 接收路径 | 每个 SU 使用紧凑接收区，完成后由 Rust 按请求位置组装，再统一解码；修正早期共享输出被反复注册的问题 | `f1e2ed6`，替代 `0dc7e2f` 的接收方式 |
| 补充 UCX 错误证据 | 记录服务端回复和完成确认错误，保留既有超时行为 | `56b11e5` |

控制面继续负责元数据与调度，payload 经 storage manager、native client 和存储服务传输。
上述优化没有改变 SU 路由，也没有按硬件型号、负载名称或固定 SU 数量添加专用路径。
这不代表所有拓扑已通过性能验收。

## 测量口径与固定条件

使用 [原有性能脚本](../scripts/performance_test/perftest.py) 的完整公开 API 计时，
包含脚本的 actor 调用等待。每个有效用例必须完成四轮，首轮计入，profiling 另起调用。
保留 `PUT → LIST → GET → CLEAR` 顺序，数据创建、LIST、CLEAR 和轮间等待不计入吞吐时间。

这里沿用脚本的 E2E/Total 定义：

- PUT：`payload_bytes × 8 / put_seconds / 1e9`。
- GET：`payload_bytes × 8 / get_seconds / 1e9`。
- E2E：`2 × payload_bytes × 8 / (put_seconds + get_seconds) / 1e9`。

三项均取各轮速率的算术平均，单位为十进制 **Gb/s**。
E2E 是 PUT 与 GET 的合计有效吞吐，不是整个四步流程的耗时吞吐，也不是纯网络带宽。
脚本原 CSV 使用 `GiB × 8 / 秒`，换算为十进制 Gb/s 的系数为 `1.073741824`。

| 项目 | 当前固定条件 |
| --- | --- |
| 拓扑 | 两个物理节点；writer/reader 在节点 0，单个存储服务在节点 1；全部 payload 远端 |
| Medium | batch 4096，15 个字段，sequence 32768 |
| 数据 | 普通为 float32；complex 使用原脚本的 regular、nested、string 组合 |
| 应用字节 | 普通 8,053,063,680；complex 6,710,927,360 |
| 逻辑存储单元 | 集成版 16 SU，额外检查 8 SU；参考版实际为 1 个 native 存储单元 |
| 执行资源 | client concurrency 8，copy worker 8，pipeline 8，server worker/session 名额 64 |
| 内存与连接 | chunk 64 MiB，inflight payload credits 512 MiB，lazy connection |
| 软件 | Linux x86_64，CPython 3.13，Torch 2.15.0+cpu，TensorDict 0.14.3，Ray 2.61.0，UCX 1.23.0 |
| UCX 设置 | `rc,self`；RMA/RNDV rail 上限均为 8，最小 RMA chunk 1024 B；设备由运行时探测；host 非阻塞注册关闭 |
| Read 设置 | `TQ_UCX_READ_BYTES=268435456`，`TQ_UCX_READ_OPERATIONS=256`，`TQ_UCX_COALESCE_BYTES=8388608` |
| 数值库线程 | OMP、OpenBLAS、MKL 线程数均为 1 |

这些是当前测量的完整关键条件，不是跨环境推荐配置或默认值证明。
优化过程中保持这些条件不变；通用资源策略仍需内部改进，不能依赖用户逐机调参。

## 最新完整 Medium 结果

环境 A，同一节点对顺序运行集成版与参考实现。
集成版 `f1e2ed6`；参考实现 `bf17900fca021fab7ecb76f3217f1913efcc7888`。
以下四个用例均成功完成四轮；整组任务及其他环境的完成情况另行标注。

**逻辑存储结构未对齐：** 参考仓只解析 `rust` 配置，其实际预检记录为 1 个 native 存储单元，
不会应用 `backend.SimpleStorage.num_data_storage_units=16`。因此下面的比值用于观察
集成后的多 SU 开销，不构成配置完全等价的复现证据。数据文件已纠正此前误标的参考 SU 数。

| 数据 | 集成 PUT | 集成 GET | 集成 E2E | 参考 PUT | 参考 GET | 参考 E2E | E2E 比值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 普通 Medium | 50.67 | 13.76 | 21.18 | 40.22 | 23.62 | 29.49 | 0.72× |
| Complex Medium | 26.38 | 15.22 | 19.23 | 35.36 | 26.05 | 29.77 | 0.65× |

普通 PUT 的提升不能抵消 GET 的差距，E2E 比值也不能替代分项验收。
上述两类 Medium 的 PUT、GET 也均低于 200 Gb/s。
普通 GET 四轮约为 5.684、5.035、3.251、5.806 秒，仍有明显波动。
逐轮字节数与耗时保存在 [脱敏数据](data/2026-12-06-medium.json)，可按上面的公式重算。

环境 B 的同版本 16 SU 与参考版对照也已完成四轮：

| 数据 | 集成 PUT | 集成 GET | 集成 E2E | 参考 PUT | 参考 GET | 参考 E2E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 普通 Medium | 39.83 | 12.88 | 19.02 | 37.52 | 21.96 | 27.32 |
| Complex Medium | 22.40 | 11.99 | 15.57 | 33.38 | 21.34 | 25.69 |

两份实现的 PUT、GET 都远低于 200 Gb/s；既需削减接入开销，也需继续定位 native 路径。
该组的 8 SU 检查也已完成，仍为相同源码、同一节点对、四轮含首轮：

| 数据 | 8 SU PUT | 8 SU GET | 8 SU E2E | 16 SU E2E | 8/16 SU E2E |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 Medium | 39.21 | 14.82 | 20.86 | 19.02 | 1.10× |
| Complex Medium | 17.55 | 11.43 | 13.42 | 15.57 | 0.86× |

普通 E2E 略有提高，complex 仍下降约 14%，不能判定通用性通过。
本组 6 个用例全部完成四轮，两节点结果归档已通过完整性校验。
以下保留环境 B 的旧版对照（`0dc7e2f`，16 SU），不混作新修复结果：

| 数据 | 集成 PUT / GET / E2E | 参考 PUT / GET / E2E | E2E 比值 |
| --- | ---: | ---: | ---: |
| 普通 Medium | 44.51 / 5.64 / 9.25 | 39.31 / 21.94 / 27.57 | 0.34× |
| Complex Medium | 10.20 / 6.60 / 7.95 | 31.06 / 21.94 / 25.52 | 0.31× |

## 与历史文档基准的差距

参考来源：[公开的六档复测记录](https://github.com/ji-huazhong/tq_rust/blob/b216bab/docs/results/cluster-a-general64-retest-six-workloads-20261206/README.md)。
实测源码 `f04a2990533d393d60769d57473ba760d3aed8fb` 与当前参考版本的
`rust/`、`transfer_queue/` 源码相同。

| 历史数据 | 总 PUT | 总 GET | 远端 PUT | 远端 GET |
| --- | ---: | ---: | ---: | ---: |
| 普通 Medium | 484.40 | 463.56 | 242.20 | 231.78 |
| Complex Medium | 371.61 | 210.66 | 185.81 | 105.33 |

历史测量为 aarch64、每节点一个服务，本地/远端应用字节各半，copy worker 32、
ready connection budget 16、server worker 16、三轮含首轮；Torch 2.10.0、Ray 2.55.1。
远端和总吞吐使用同一个完整 API 时间，不能把总吞吐与当前全远端结果直接相除。
这些差异尚未被证明是性能落差的原因，更不能通过改变当前条件消除差距。
**即使追平当前较慢的同节点参考实现，也不能单独宣称历史文档性能已复现。**

## GET 根因与修复证据

独立诊断确认：旧共享输出路径在每个 SU 注册完整结果列，16 SU 导致累计注册字节为读取字节的 16 倍。
`f1e2ed6` 将每个 SU 的接收范围缩小为其实际列数据，累计注册量降到 1 倍。

| 源码 | 数据 | SU | native 读取 GiB | 累计注册 GiB | 注册倍数 | 注册活动区间并集（秒） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `e4f3ac4` | 普通 | 16 | 7.500 | 120.000 | 16× | 16.700 |
| `f1e2ed6` | 普通 | 16 | 7.500 | 7.500 | 1× | 1.193 |
| `e4f3ac4` | Complex | 16 | 6.250 | 100.002 | 16× | 3.373 |
| `f1e2ed6` | Complex | 16 | 6.250 | 6.250 | 1× | 2.441 |

诊断不属于四轮验收，前后分配也不同；这证明注册放大的消除，不是严格的性能倍数实验。
native 字节含列编码开销，与应用 payload 略有区别。累计注册量不等于同时驻留内存。
阶段时间先按活动区间取并集，不把并发线程时间相加；不同阶段仍可重叠。

新路径还有一次 native 组装复制。普通/complex 的复制区间并集分别约为 0.930/1.540 秒，
complex 的最终 Python 解码约为 0.659 秒。它们和注册、Read 可能重叠，不能相加为 API 耗时。
注册仍然昂贵，临时接收区与最终结果同时存在时的内存峰值也需要继续核实。

旧版 `e4f3ac4` 的额外 8 SU 检查曾出现明显退化：

| 数据 | 16 SU PUT / GET / E2E | 8 SU PUT / GET / E2E |
| --- | ---: | ---: |
| 普通 Medium | 39.07 / 6.06 / 9.81 | 38.90 / 3.77 / 6.77 |
| Complex Medium | 24.76 / 7.99 / 11.95 | 25.87 / 3.31 / 5.85 |

新路径 `f1e2ed6` 的 8 SU 四轮已完成，与上面的最新 16 SU 使用同一节点对：

| 数据 | 8 SU PUT | 8 SU GET | 8 SU E2E | 最新 16 SU E2E | 8/16 SU E2E |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 Medium | 43.71 | 15.46 | 21.85 | 21.18 | 1.03× |
| Complex Medium | 24.50 | 13.11 | 16.75 | 19.23 | 0.87× |

8 SU 独立诊断的普通/complex 累计注册量均为 native 读取量的 1 倍。
注册放大已消除，但 complex E2E 仍下降约 13%，不能判定通用性通过。
本组 6 个用例全部完成四轮，两节点结果归档已通过完整性校验。

环境 B 的最新独立诊断进一步确认接收注册仍是主要开销：

| 数据 | GET 秒 | 注册区间并集秒 | Read 区间并集秒 | 结果复制区间并集秒 |
| --- | ---: | ---: | ---: | ---: |
| 普通 Medium | 3.489 | 3.267 | 0.115 | 1.487 |
| Complex Medium | 4.215 | 3.214 | 0.136 | 1.750 |

这里的 Read 区间包含软件提交、推进和等待，不能称为纯 DMA；各列区间可能重叠。
本组端口计数显示 8 个 RDMA 端口均有近似均衡的字节增量，每端口每方向约 9.38 GB。
这支持多端口实际参与，不能证明它们持续满载。端口计数还包含预检和独立诊断，不与单次 API 时间相除。

同一次环境 B 诊断的线程资源计数进一步指向内存准备开销：

| 数据 | GET 接收注册轻微缺页 | GET 结果复制轻微缺页 | PUT 快照复制区间秒 | PUT 发送注册区间秒 |
| --- | ---: | ---: | ---: | ---: |
| 普通 Medium | 1,966,117 | 1,966,082 | 0.615 | 0.858 |
| Complex Medium | 1,638,277 | 1,638,435 | 0.386 | 1.430 |

缺页按对应 worker span 求和，阶段区间仍取并集；不能将并发时间相加。
只读取带有效线程 CPU 计数的 span 的 rusage，传输事件的同名值数组有其他含义。
这些证据尚不能识别具体的内核锁或证明所有 PUT 等待都来自前处理。

参考开发记录中，[有界注册窗口与输出重排](https://github.com/ji-huazhong/tq_rust/blob/b216bab/docs/design/registered-stream-probe.md)
提供了可借鉴的所有权与复用规则，但其机制吞吐不包含完整 API，不能直接作为本项目收益。
[渐进注册](https://github.com/ji-huazhong/tq_rust/blob/b216bab/docs/design/incremental-target-registration.md)、
[预触页](https://github.com/ji-huazhong/tq_rust/blob/b216bab/docs/design/get-cold-preparation-next.md)和
[接收准备资源观测](https://github.com/ji-huazhong/tq_rust/blob/b216bab/docs/results/cluster-a-receive-resources-20261206/README.md)
也记录了完整收益不成立或原因未决的边界，后续不能把这些实验直接当作已验证的产品优化。

## 验证与后续工作

### GET layout 合并保持紧凑表示

此前多 SU 合并会把相同 shape 展开为每行一个对象，再转回 `RowValues`。
现在只构造逻辑行到来源行的映射，借用原 shape/size 构造紧凑元数据；
保留批次状态、字段兼容性、行排列和结果发布校验，没有依赖固定 SU 数。

Notebook 上使用同一普通 Medium fixture、每组四轮含首轮，每轮 100 次。
计时包含 merged layout、虚拟输出分配与释放，不触碰 payload，不执行网络或公开 API。
[逐轮数据](data/2026-12-06-notebook-layout.json)记录基线和候选源码文件校验值。

| SU | 修改前每次 ms | 修改后每次 ms | 耗时下降 |
| --- | ---: | ---: | ---: |
| 16 | 3.793 | 0.796 | 79.0% |
| 8 | 3.873 | 0.799 | 79.4% |

重跑命令：

```sh
cargo test --release --locked --lib batch_read::tests::merge_layout_metadata -- --exact --ignored --nocapture --test-threads=1
```

这减少约 3 ms 的规划开销，不等于 GET 吞吐已达标。普通 Medium 在 200 Gb/s 下
整个 PUT 或 GET 各只有约 322 ms；仍需解决注册和复制的秒级耗时。

### 结果容器只构造一次

SimpleStorage 适配层原先先构造 TensorDict，再把普通张量逐字段替换成 nested tensor。
现在先解码到字段字典，完成原有 nested 包装，最后统一构造 TensorDict；保留标量、
变长行、对象和结果独立可写语义。公开 native Client 的 dense 返回行为没有变化。
`python.decode` 观测范围覆盖完整结果构造，包含 nested 包装与最终 TensorDict。

[CPU 诊断](../scripts/diagnostics/get_decode_probe.py)以普通 Medium 的列数和 shape
构造真实结果视图；输入缓冲在计时前分配，不读取 payload，不包含网络或公开 API。
两种策略分别使用新进程，每组四轮含首轮，每轮 100 次；第一调用时间单独保留。
Python 3.13.12、Torch 2.15.0+cpu、TensorDict 0.14.3，依赖与线程设置不变。

| 构造方式 | 四轮每次平均 ms | 新进程第一调用 ms |
| --- | ---: | ---: |
| 先构造容器，再替换字段 | 1.641 | 6.457 |
| 先处理字段，再构造容器 | 1.474 | 6.185 |

观测到约 10.2% 的构造耗时下降，绝对值约 0.167 ms，不作为 E2E 提升的证据。
[逐轮数据](data/2026-12-06-notebook-decode.json)与诊断一并保存：

```sh
PYTHONPATH=. python scripts/diagnostics/get_decode_probe.py container-first
PYTHONPATH=. python scripts/diagnostics/get_decode_probe.py fields-first
```

### RDMA 响应保持已解码状态

RDMA descriptor 已包含结构化 `Response`，接收端此前为调用输出校验而重新
MessagePack 编码，校验内部又解码一次。现在注册准备直接接收结构化响应；
来自网络的普通流式回复仍在进入校验前解码。compact layout 展开、行与字段校验、
长度校验和失败后的写授权回收共用原来的路径，不减少验证，也不修改线格式。

UCX release 编译通过，启用 UCX feature 的输出校验测试 23 passed，覆盖 compact、
重复/乱序行、变长与空列、未完成/失败结果不能发布。Notebook 没有可用 RDMA
设备文件；两个实际 UCX 传输测试返回 `Destination is unreachable`，不能计为通过。
本项尚无独立阶段计时或实际 RC/E2E 性能结论。

### 整体调用链的优先级

重新核对环境 B 已保存的 `f1e2ed6` 普通 Medium 独立诊断：

| 区间 | 调用数 | 活动区间并集 ms |
| --- | ---: | ---: |
| controller 请求，PUT 与 GET 合计 | 3 | 14.958 |
| PUT 路由字段选取 | 240 | 4.038 |
| PUT 包装输入批次 | 16 | 46.366 |
| GET prepare 调用，含调度等待 | 16 | 50.381 |
| GET execute 调用，含调度等待 | 16 | 3410.754 |

这些区间可以重叠，不能相加或直接当成 CPU 执行时间。controller 的元数据职责
保持独立，当前数据不支持把绕过 controller 当作主要优化方向。

注册前的接收列仍在 `ReadBatch::prepare` 为全部分组分配；分组消费虽已缩短
保留时间，下一组却已经持有不同分配，因此不能自然复用刚释放的内存。
后续重点评估在原有额度下按需准备紧凑接收区、复用已释放资源及其注册成本，
同时核算首次准备、最终复制和释放。不能仅增大缓存、跨 UCX context 复用句柄，
或为了省复制而改变结果的可写性、行顺序和通用 TensorDict 契约。

本轮三项精简的验证结果：macOS Rust 153 passed、4 ignored；完整 Python
1046 passed、19 skipped；Linux native storage 21 passed、1 skipped；显式启用
Rust backend 的公开 KV/link 测试 136 passed、2 skipped；UCX feature 输出校验
23 passed。compileall、格式检查、UCX release 扩展与 wheel 构建通过。
真实 RC 传输和固定条件下的普通 Medium E2E 将在具备 RDMA 的双节点环境复测；
当前没有新的 E2E 吞吐，200 Gb/s 目标仍未达标。

### 普通 Medium 的 Notebook CPU 筛选

[可重跑的诊断](../scripts/diagnostics/get_assembly_probe.rs)直接调用生产
`WriteGrant` / `CopyExecutor`，使用 4096 行、15 个 float32 字段、每行字段宽度 32768、
16 SU 交错行映射、8 个复制 worker。已初始化的紧凑源缓冲在计时外，输出分配、
可选页准备、复制与释放在计时内，值检查不计时。它不执行网络或公开 API，不能换算成 E2E 验收。
每个条件使用新进程，四轮含首轮；原始数值见 [CPU 诊断数据](data/2026-12-06-notebook-assembly.json)。

| 条件 | 分配秒 | 准备秒 | 复制秒 | 释放秒 | 合计秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 按需触页 | 0.0006 | <0.0001 | 0.3836 | 0.0367 | 0.4209 |
| 私有输出大页提示 | 0.0005 | <0.0001 | 0.3943 | 0.0322 | 0.4271 |
| 私有输出提前触页 | 0.0006 | 1.0251 | 0.2237 | 0.0268 | 1.2762 |

提前触页只是把开销移到准备阶段，合计约为基线的 3.03 倍；本轮不采纳。
大页提示没有观察到收益。该环境的系统透明大页策略为 `never`，advice 返回成功也
不能证明使用了大页；没有改变系统设置，不能将此结果推广为其他策略下的结论。
这些结果也尚未验证 `bb9eee9` 的分组释放在真实 GET 中是否有收益。

运行普通对照：

```sh
cargo test --release --locked --lib output::assembly_probe::assembly_demand_pages -- --exact --ignored --nocapture --test-threads=1
```

将测试名分别换成 `assembly_hugepage_advice` 与 `assembly_populate_write` 可复现其他条件。
这是显式执行的 Linux 诊断，源与输出合计约 15 GiB；默认测试不运行这些测量。
新增诊断在 Linux release 原生测试中验证：160 passed、6 ignored。
另以独立提交修复了 Linux 无 UCX feature 时 recorder 诊断引用不可用符号的编译问题。

候选 `bb9eee9` 复用已有分组完成通知，在一组接收完成后立即组装并释放紧凑接收区，
复制完成后才归还原有额度。没有增加线程、预算或配置，也不依赖固定 SU 数。
它只缩短临时数据的保留时间，不改变总复制字节，也不等于已经证明吞吐提升。
新增回归故意阻塞另一组回复，要求已完成组的临时分配先释放，并验证最终输出与额度归还。

候选验证：Rust 153 passed、3 ignored；完整 Python 1046 passed、19 skipped；
Linux native storage 22 passed、1 skipped；Rust-enabled KV/link 136 passed、2 skipped；
compileall、格式检查和 UCX release 构建通过。开发 Notebook 未暴露 RDMA 设备文件，
RC 预检不可用；先进行独立 CPU 路径筛选，当前尚无该候选的双节点 E2E 结果。
按照最新迭代顺序，先优化普通 Medium，待 PUT、GET 达标后再优化 complex Medium。

`f1e2ed6` 已取得的验证结果：

| 检查 | 结果 |
| --- | --- |
| `python -m compileall -q transfer_queue tutorial tests` | 通过 |
| 完整 Python 回归，macOS arm64 | 1046 passed，19 skipped |
| `cargo test --locked` | 152 passed，3 ignored |
| Linux native storage smoke | 21 passed，1 skipped；额外局部失败不发布结果用例 1 passed |
| Linux Rust-enabled 公开 KV/link E2E 子集，ZMQ | 136 passed，2 skipped |
| Linux UCX release build | 通过；跨节点 preflight 与上表四轮用例通过 |

优先继续在目标测试环境使用普通/complex Medium 定位完整 E2E，保持原验收条件。
正确性检查覆盖不同 SU 数、重复/乱序 key、结果可写性及局部失败，但不替代跨环境性能验证。

- 查明参考实现自身远低于历史文档的开销，按相同口径拆分注册、复制、解码与控制面等待。
- 审核按物理 endpoint 重复创建 client 工作池、缓存和额度的行为，防止增加节点时资源成倍增长。
- 核实紧凑接收区与最终输出的内存生命周期，避免临时内存随批次或 SU 分组无界扩张。
- 继续定位新路径 8/16 SU 对照中的 complex 退化，并完成另一环境验证；持续推进能力与吞吐波动均需检查。
- Small/Large、ZMQ/TCP 的当前版本完整矩阵仍待补齐；历史 Large GET 超时尚未定位，不视作已修复。

本次记录只导出选定数值与公开源码引用，不包含运行平台原始产物。
预检已经发现请求配置中的 SU 数与参考版实际值不一致；后续比较必须依据实际值，
保持集成版 16 SU 条件，不以减少 SU 数获得表面上的性能达标。

### 接收分组按需分配与释放后复用

紧凑接收列改为在已有额度获准后分配；最后一个持有者释放后，底层存储归还
现有客户端缓存，与 PUT 快照共用原来的 256 MiB 上限。最终结果仍独立分配，
缓存关闭后的延迟归还直接丢弃，失败接收也只归还长度为零的缓冲，不暴露未初始化数据。
注册失败后仍被持有的内存不能提前回收；没有跨 UCX context 复用注册句柄。

Notebook 的隔离诊断只测生产接收分配、每页首次写入和释放，8 个 worker，
普通 Medium 几何尺寸；每个条件新进程，四轮包含首轮。诊断不执行完整 payload
复制、RDMA 注册、网络或公开 API，不能当成 E2E 提升。

| SU 数 | 不复用，平均 ms | 复用，平均 ms |
| --- | ---: | ---: |
| 16 | 111.264 | 12.269 |
| 8 | 150.873 | 25.836 |

同一候选的最终组装重测：复制平均 0.398793 秒，分配、复制与释放合计
0.431461 秒。该部分仍使用独立输出，没有观察到最终复制加速的证据。
[逐轮数据](data/2026-12-06-notebook-receive-reuse.json)保留源码摘要和测量边界。
现有诊断命令将测试名换为 `receive_uncached_16`、`receive_pooled_16`、
`receive_uncached_8`、`receive_pooled_8` 即可重跑接收分配对照。

原生回归 157 passed、4 ignored，UCX feature 输出校验 24 passed；覆盖延迟分配、
重复准备、失败不发布、最后持有者释放、保留结果独立可写、关闭与 fork 后归还。
UCX release wheel 已构建，并核对测试扩展与 wheel 内扩展摘要一致。
Linux native storage 21 passed、1 skipped；显式启用 Rust backend 的公开
KV/link 回归 136 passed、2 skipped。
完整 Python 回归 1046 passed、19 skipped；compileall、Rust 格式与 diff 检查通过。
真实注册成本和 E2E 收益仍待具备 RDMA 的双节点测试；本轮先冻结候选进行普通
Medium E2E，继续保留原验收条件与额外 8 SU 对照，记录 PUT/GET 秒数及十进制 Gb/s。
