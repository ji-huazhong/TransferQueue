# 共享 UCX 注册与关闭回归候选

[六组基线](2026-12-09-six-case-baseline.md)的 Complex Medium 完成四轮计时后，
在 `tq.close()` 内触发 UCX mlx5 注册缓存清理断言，报告 4 个 LRU 条目残留。
根因尚未确认；不能将 Ray 的通用故障提示当作 OOM 证据。

## 候选改动

源码 `cbc68fd` 将 `ucp_mem_map`、`ucp_mem_unmap` 和 `ucp_rkey_pack` 纳入
已有共享 worker 锁。显式内存操作与 worker 推进可能修改同一 transport
注册缓存，候选统一两条路径的并发边界，没有增加锁、配置或线程。
完成或取消并排空传输后才注销的顺序，以及注销失败时保留分配的规则不变。

新增回归让 8 个 owner 共享 context，并发执行 512 次注册、key 打包和注销，
最后关闭 context。测试复用生产代码的注册所有权与 key 打包入口，没有扩张
公开 API，也没有用特殊 workload 判断选择运行时路径。

## 验证状态

- `python -m compileall -q transfer_queue tutorial tests` 通过。
- 完整 Python 测试：1,066 passed、30 skipped。
- 本地 Rust：182 passed、4 ignored；格式检查通过。
- UCX 路径 Rust 类型检查通过；本地 macOS 不能替代真实 UCX C 编译及运行。
- 双节点真实 Linux/UCX C 编译与回归通过。完整构建日志确认两端均运行并通过
  新增并发注册、key 打包和关闭测试；两端 Python UCX 集成检查各 16 项通过。
- 三组首轮 profiling 用例均成功，包含完整关闭。两端归档校验和、147 个源码
  文件、原生扩展、原性能脚本、预检与 trace 完整性全部通过核验。

## 首轮性能

源码仍为 `cbc68fd`，Complex Medium、普通 Small、普通 Large 共用同一对节点。
原负载、16 SU、ready、全远端、线程、连接、缓存及在途预算不变；GET 包含完整
输出释放。profiling 开启，不代替四轮无采集验收。两端 THP=`madvise`、
defrag=`never`，每节点可用 **8 × 200 Gb/s NVIDIA ConnectX-7 PF，RoCE v2**。
端口数量和标称速率不代表已证明的同时传输 rail 数。

| 数据 | PUT 秒 | GET 秒 | PUT Gb/s | GET Gb/s | E2E Gb/s |
|---|---:|---:|---:|---:|---:|
| 普通 Small | 0.083770 | 0.037015 | 28.84 | 65.27 | 40.00 |
| 普通 Large | 2.676082 | 2.447245 | 176.32 | 192.81 | 184.20 |
| Complex Medium | 2.294616 | 1.004787 | 23.40 | 53.43 | 32.54 |

Small GET 超过 40 Gb/s，Large 本轮双向超过当前 170 Gb/s 门槛，仍需验证
四轮稳定性；complex 尚未达标。三组均未复现关闭崩溃，但一次成功不能证明
偶发问题已消失，根因也未完全证实。本轮没有同节点前后源码对照，不把跨任务
吞吐差值都归因于锁调整。尚未验证的 PUT 流水线不在本轮源码中。

## 分阶段证据与后续方向

下表为阶段覆盖的墙钟并集；多个阶段有包含或重叠，不能相加，也不是可直接
节省的耗时。累计线程 CPU 另列在原始数据中，不与墙钟混用。

| 用例 / 方向 | 阶段 | 覆盖秒 |
|---|---|---:|
| Large PUT | 客户端快照复制 | 2.067 |
| Large GET | 输出复制 | 2.126 |
| Large GET | RDMA Read | 0.597 |
| Large GET | 输出释放 | 0.233 |
| Complex Medium PUT | Python 列准备 | 1.076 |
| Complex Medium PUT | 原生源布局准备 | 0.480 |
| Complex Medium GET | Python 解码与组装总区间 | 0.658 |
| Complex Medium GET | 其中 NonTensorStack 组装 | 0.389 |
| Complex Medium GET | 其中对象解码 | 0.245 |

Complex PUT 的代码检查发现，路由后的普通字符串列表会先通过 tensor 打包
尝试及 NonTensorStack 包装，再转回列表交给原生字符串编码器。后续优先评估
直接保留对象行，保持类型、异常与所有权约束，减少中间包装。

Complex GET 的合并读取路径等待全部传输后才解码；独立原生客户端已有按完整
列分组解码的能力，集成路径尚未复用。后续评估让已完成的列提前解码，仍须
保留多节点、多 SU、输出行序、预算与失败排空的通用语义。

[完整脱敏数据与核验状态](data/2026-12-09-registration-close.json)。
