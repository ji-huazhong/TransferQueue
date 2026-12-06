# 普通 Medium 双节点复测

使用原有 `scripts/performance_test/perftest.py`，4096 行、15 个 float32 字段、每行字段宽度 32768；单次 payload 为 8,053,063,680 字节。双节点全远端，16 SU 验收，另做 8 SU 通用性对照。

四轮包含首轮；耗时为四轮算术平均，吞吐为逐轮十进制 Gb/s 的算术平均，不能直接用平均耗时的倒数替代。PUT/GET 包含公开 API 与 benchmark actor 调用；数据生成、LIST、CLEAR 与轮间等待不计入吞吐。

并发、复制 worker、pipeline 均为 8，连接保持 lazy；chunk 64 MiB、inflight 512 MiB、客户端缓存 256 MiB、服务端 64 worker。软件与网络设置沿用既有验收条件。参考实现使用同一节点对，但实际为一个 native 存储单元；不同版本的调度节点不保证相同，不能把版本间数值差直接归因为代码。

| 版本 | 实现 / SU | PUT 秒 | GET 秒 | PUT Gb/s | GET Gb/s | 合并 Gb/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `b2ff910` | integration / 16 | 1.844 | 5.293 | 39.67 | 12.22 | 18.37 |
| `bf17900` | reference / 1 | 1.781 | 2.874 | 38.50 | 22.45 | 28.04 |
| `b2ff910` | integration / 8 | 1.865 | 5.119 | 39.41 | 12.66 | 18.85 |

`b2ff910` 包含 layout、解码和 RDMA 响应处理的精简，尚未包含接收缓冲复用。接收缓冲复用实现位于 `6e21479`。原候选 `b6d6263` 未分配节点，未产生 E2E 结果；在同一运行实现上加入完整 E2E profiling 入口 `9704710` 后，已在环境 A 完成一组四轮测试，结果见下。

该候选的正确性验证：Rust 157 passed、4 ignored；完整 Python 1046 passed、19 skipped；Linux native storage 21 passed、1 skipped；Rust-enabled 公开 KV/link 136 passed、2 skipped；UCX feature 输出校验 24 passed。compileall、Rust 格式、diff 检查和 UCX release wheel 构建通过。

运行包的扩展与 Notebook 实测扩展摘要一致，144 个源码文件摘要与冻结工作树一致。Notebook 的 CPU 页准备与最终复制数据另见[开发记录](2026-12-06-rust-backend.md)，不作为 RDMA 注册或 E2E 结论。

[逐轮秒数与独立诊断](data/2026-12-07-medium.json)。诊断在验收四轮之外执行，其阶段区间可重叠，不能相加为总耗时。当前 PUT/GET 均未达到 200 Gb/s。

当前阶段目标是普通 Medium 的 PUT、GET 四轮平均耗时分别 ≤ 0.4 秒，包含首轮，约对应 161.06 Gb/s。后续直接在双节点 E2E 采集 profiling 并优化，保持原负载与预算。

新的诊断入口为 `scripts/diagnostics/traced_perftest.py`：使用原 perftest 参数，设置绝对路径 `TQ_TRACE_DIR`，记录 driver、actor、公开 API、自然 GC 与原生阶段。原 actor 的返回值释放保持在计时内。按最新迭代范围只跑一组普通 Medium、16 SU、四轮 PUT/GET，并在这四轮采集 profiling；不自动追加参考实现、8 SU 或额外四轮。结果明确包含采集开销。Ray 功能 smoke 验证了 driver/actor/API 的嵌套关系与最终输出释放事件；这次小数据检查仅验证采集链路，不作为 Medium 性能结果。


## 当前实现：完整 E2E profiling

源码 `9704710`，环境 A，16 SU，普通 Medium，仅一组四轮 PUT/GET。
运行成功，两个 worker 均正常退出，逐轮 CSV、trace 完整性检查与归档摘要校验通过。
下表包含采集开销，不能标为无采集的正式验收；此前环境 B 的未采集结果也不是同节点 A/B。

| 轮次 | PUT 秒 | GET 秒 | PUT Gb/s | GET Gb/s | E2E Gb/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.513 | 2.895 | 25.63 | 22.25 | 23.82 |
| 2 | 1.324 | 2.174 | 48.65 | 29.63 | 36.83 |
| 3 | 1.329 | 2.299 | 48.47 | 28.02 | 35.51 |
| 4 | 1.312 | 2.282 | 49.10 | 28.23 | 35.85 |
| 平均，含首轮 | 1.620 | 2.412 | 42.96 | 27.04 | 33.00 |

E2E 为每轮 `payload_bytes × 16 / (PUT秒 + GET秒) / 1e9`；表中平均为逐轮值的算术平均。
GET 的观测速率高于早先环境 B 的 12.22 Gb/s，但硬件/节点与采集方式都发生变化，
不能把全部增幅归因于代码。接收缓存四轮共命中 830/960 次，命中率约 86.46%，
说明复用路径已实际生效；不等于证明 UCX 注册缓存命中。

[逐轮 E2E 与完整客户端 profiling](data/2026-12-07-normal-medium-e2e-profile.json)
保留四轮数据。GET 分段的四轮均值如下：

| 观测区间 | 秒 | 解释 |
| --- | ---: | --- |
| 公开 API | 1.973 | actor 内的同步接口调用 |
| actor 外侧等待 | 0.005 | E2E 减 actor 时长，包含调用和采集边界开销 |
| layout/快照请求 | 0.979 | 含远端请求等待，不能当成纯布局转换 CPU 时间 |
| 接收注册 | 0.550 | 活动区间并集；每轮约 26.6 万次缺页 |
| RDMA Read | 0.238 | 活动区间并集 |
| 输出复制 | 0.777 | 活动区间并集；复制 worker 每轮约 196.6 万次缺页 |
| 最终输出释放 | 0.434 | 位于 API 返回之后、原 actor 返回之前，完整 E2E 必须保留 |

阶段可重叠，不能相加。最终输出释放占 actor 与 API 差额的绝大部分，
这说明此前直接在一个进程调用 PUT→GET 并保留结果的诊断漏掉了真实测试的一段成本。
但它只能解释本次测量，不能用其数值倒推另一环境的完整差额。
本轮客户端 trace 完整；服务端没有 trace，layout/快照等待及 PUT 远端成本还需进一步定位。
PUT 的请求 payload 发送区间约 1.277 秒，发送注册约 0.420 秒，输入快照复制约 0.305 秒；
三者也可以重叠，仍需结合服务端观察判断关键路径。

下一步继续只优化这一组：保持缓存、并发和完整结果生命周期约束，定位请求等待、
输出首次触页/复制/释放以及 PUT 传输路径。PUT、GET 各 ≤ 0.4 秒的阶段目标仍未达到。

## 补齐服务端观察

源码 `14d70d8`，运行实现不变，环境 A 的另一对节点，仍为 16 SU、普通 Medium、
四轮包含首轮。新增服务端 trace；以下不是同节点代码优化对照。

| 轮次 | PUT 秒 | GET 秒 | PUT Gb/s | GET Gb/s | E2E Gb/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.789 | 3.130 | 23.10 | 20.59 | 21.77 |
| 2 | 1.336 | 2.250 | 48.21 | 28.63 | 35.93 |
| 3 | 1.466 | 2.273 | 43.95 | 28.35 | 34.47 |
| 4 | 1.305 | 2.132 | 49.35 | 30.22 | 37.49 |
| 平均，含首轮 | 1.724 | 2.446 | 41.15 | 26.95 | 32.41 |

四轮调用、普通/复杂数据功能预检和客户端 trace 汇总均通过。任务在测量结束后的
采集检查失败：脚本误查 `server.handle`，UCX 实际记录 `server.prepare`。
保留失败状态；下载两端归档并核验后，六份 trace 均有完整性 checkpoint，无丢失或写入错误，
且确有 1926 条 `server.prepare`。已修正后续采集检查，未修改本次冻结运行包。

按请求上下文关联两端后，热态 GET 前八个快照请求的服务端处理约为 1–2 ms，
发送约 2.5 KB 元数据时，`ucp_tag_send_nbx` 的单次调用却为 0.43–0.75 秒，
主要是内核 CPU 时间。之后的同类请求约为毫秒量级。
这把等待定位到原生元数据发送调用，不能再归为布局计算或 payload Read。
两端各自计时；没有直接相减跨主机的 monotonic 时间戳。
注册缓存清理等内部原因仍是待验证假设，尚无调用栈证明。

[逐轮数据、客户端阶段和关联后的服务端时长](data/2026-12-07-normal-medium-server-profile.json)。
候选改动让控制帧和包头使用 UCX 的 `FAST_CMPL` 本地完成提示，payload 保持原选择；
没有增加配置、线程或预算。该提示允许 UCX 避免瞬时元数据注册，但不保证具体协议，
也不等于已经消除成本。复测必须同时核对完整 GET、后续注册和复制，
防止把发送成本移到另一阶段后误报收益。

候选 `a76e9e4` 的验证：完整 Python 1046 passed、19 skipped，基础 Rust 157 passed、
4 ignored；两端各 11 项 UCX 原生收发测试和基础存储回归通过。
UCX 1.23 头文件的 C 编译检查、compileall、Rust 格式和 diff 检查通过。
原生扩展以离线构建包在测试节点编译，Rust 仍为 1.100，复用原 UCX 1.23 库和 Python 依赖；
两端扩展摘要一致。新一组四轮吞吐尚待回收，以上正确性验证不代表性能达标。


## 控制帧本地完成提示复测

源码 `5b7b2e8`（原生实现 `a76e9e4`），环境 A 的新节点分配。16 SU、普通 Medium、
四轮包含首轮及双端 profiling；功能预检、trace 完整性与归档摘要核验通过，两端正常退出。

| 轮次 | PUT 秒 | GET 秒 | PUT Gb/s | GET Gb/s | E2E Gb/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.599 | 3.255 | 24.79 | 19.79 | 22.01 |
| 2 | 1.343 | 2.187 | 47.96 | 29.46 | 36.50 |
| 3 | 1.336 | 1.954 | 48.23 | 32.97 | 39.17 |
| 4 | 1.338 | 2.026 | 48.13 | 31.79 | 38.29 |
| 平均，含首轮 | 1.654 | 2.355 | 42.28 | 28.50 | 33.99 |

[逐轮结果与关联 profiling](data/2026-12-07-normal-medium-metadata-completion.json)。
热态 layout 区间降至 4.6–6.4 ms，元数据发送的长停顿在本次 trace 中消失。
但服务端源注册出现约 0.49–0.58 秒的长调用，之前主要出现在元数据发送处的成本
至少部分转移到后续路径。该提示不能被描述为已经消除注册清理开销。
客户端 GET 注册、Read、输出复制、最终释放的四轮区间并集均值分别为
0.765、0.389、0.908、0.487 秒；这些区间可重叠，不能相加。目标仍未达到。

后续将机制明确、正确性验证通过的优化组合后执行同一组四轮 E2E，保留每项原子提交。
节点分配和首次调用会掩盖小幅收益，不能凭单次总体波动断言某个优化有效或无效；
也不能把多个重叠区间的下降直接累加为预计收益。联合查看完整生命周期与阶段证据，
核对成本是否转移，保持既有负载、并发、内存预算、软件与网络设置。


## 跨分区共享最终列

候选由两项原子修改组成：`3cf03c4` 在同一 I/O owner 上按 peer 顺序执行多个请求，
保留共享的最终列注册；`cab10b0` 按完整结果的字段字节数分组，让同一 native client
下各逻辑分区直接写入最终列。列分组使用现有 owner 数量与 admission 字节额度，
不依赖 SU 数量、行数、GPU 型号或 benchmark 名称。单列只在负责它的 owner 上注册一次。
同一 peer 的请求仍遵守原逐请求 ACK 协议；不同 peer 可在同一 wave 推进。

已完成 wave 的写授权仍由整个组持有，全部请求排空、ACK 和 unmap 成功后才标记完成。
后续请求失败时，早先收到的数据也保持私有。独立 native client 的注册域保持分离，
沿用紧凑接收与组装；本候选没有跨 client 共享原生内存句柄。

本轮同时减少 SU 临时列、最终组装复制、重复注册和逐 SU 的 Python 执行调用。
注册仍可能同步阻塞 owner，最终结果的分配与释放仍在 API 计时内，不能预先承诺总收益。
基础 Rust 157 passed、4 ignored，存储 Python 21 passed、4 skipped；完整 Python
1046 passed、22 skipped，compileall、Rust 格式和 diff 检查通过。UCX 1.23 下的真实
原生收发 11 项、RMA 分组 6 项通过，包括重复 peer 注册复用和迟到失败不发布检查。

首次组合任务在 Python 功能门禁失败，未执行吞吐测试：新增用例对 TensorDict 字符串列
的公开索引结果调用了不存在的 `.tolist()`。`8ad1bda` 改为逐行索引比较，并让同一用例
同时覆盖 ZMQ，使本地回归也能发现这类断言错误；1/3/8 分区各一项通过，三项 UCX
参数等待真实后端验证。这些是功能用例，没有增加性能测量场景或修改负载。
修正版继续按相同条件执行组合四轮 E2E，尚无新吞吐结果。

补充检查上一组 `5b7b2e8` 的双端 trace：用请求上下文找到服务端处理，再按服务端
自身的连接/交换编号关联接收事件，未相减跨主机时钟。热态三个 PUT 的接收缓冲注册
并集为 1.241、1.272、1.260 秒，实际 payload 接收并集为 0.251、0.111、0.191 秒，
对应完整 PUT 约 1.34 秒。注册每轮恰好覆盖 128 个接收块、一个完整 payload；单次
最长约 186–218 ms，注册累计线程 CPU 约 7.5–8.3 秒。区间重叠，不能累加或当作
可直接扣除的收益；证据把 PUT 的重点指向服务端接收准备，尚不能区分缺页、pin、
provider 与旧注册清理各自所占比例。

## 社区实现借鉴

本轮重读以下公开的一手源码与文档，并结合当前 trace 判断适用范围。

| 项目与来源 | 可借鉴机制 | 当前采用或下一步核对 |
| --- | --- | --- |
| [NCCL 网络推进](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net.cc)、[注册引用](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/transport/net_ib/reg.cc) | 有界 posted/inflight/done 阶段；注册引用与最后使用者释放 | 保持原 Read 字节/操作额度，组内复用注册，全部排空后发布；继续检查同步 map 对 progress 的阻塞 |
| [NIXL 架构](https://docs.nvidia.com/nixl/getting-started/architecture/)、[UCX dedicated worker](https://github.com/ai-dynamo/nixl/blob/47321266fc1a1e03570a863088a1da9e04c9255f/src/plugins/ucx/ucx_thread_pool_engine.cpp) | 内存注册、描述符与异步传输分离；固定 worker 管理任务和在途集合 | 先在既有串行 owner 内复用；跨请求或跨 context 的长期 MR 共享需要单独解决失效、取消与存储释放合同 |
| [Mooncake Transfer Engine](https://github.com/kvcache-ai/Mooncake/blob/8cdb4290380e2854cbb73b49fa0fccfcde93d497/docs/source/design/transfer-engine/index.md) | Segment 与 BatchTransfer 分离；地址范围批处理、NIC/内存亲和 | 合并共享最终列的请求；后续以实际可达设备核对资源利用，不按设备型号设固定分支 |
| [DeepEP BufferAllocator](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/buffers/allocator.py) | 先规划最终布局，再分配/绑定存储 | GET 直接填最终列；复用元数据需绑定实际 layout 和生命周期，不能假定输入不变 |
| [Arrow Columnar Format](https://arrow.apache.org/docs/format/Columnar.html) | 连续列、变长 offsets/values、元数据与 payload 分离 | 复用现有列描述和 Python buffer 所有权；结果继续独立可写，不能直接暴露可变 storage 别名 |
| [Straw 设计](https://github.com/zhuzilin/straw/blob/1540874171009d8f363ad402d7bd07d497eaa2be/docs/DESIGN.md) | 不可变 extent、控制面/数据面分离、显式持有者 | 保留源快照直到实际 Read 完成；其共享文件系统实现提供生命周期参照，不作为 RDMA 性能证据 |

这些材料提供机制依据；第三方吞吐不能代替本项目完整 API 测量。本轮保持现有 UCX
与依赖集合。参考开发记录中已有负结果的简单预缺页、范围注册 LRU 和不受支持的
memh 导入，不因本次联合优化而直接恢复。目标仍为普通 Medium 四轮含首轮的 PUT、GET
分别达到 200 十进制 Gb/s；本负载约要求每次 0.322 秒，0.4 秒仅为中间目标。
