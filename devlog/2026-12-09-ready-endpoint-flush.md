# 等待 ready 连接完成 endpoint flush

状态：候选 `1073f3b` 已提交，性能收益待同节点对照验证。此前的 ready 已完成
协议 ping 和接收窗口注册；ping 只证明控制消息可以往返，没有明确等待
endpoint 所有现存传输通道完成连接准备。

本次在上述准备之后调用 UCX 的 `ucp_ep_flush_nbx`，使用初始化剩余时间
与原 RPC 超时的较小值。复用现有请求完成、超时关闭和清理逻辑；等待期间
继续推进共享 worker。失败不会将客户端标记为 ready。没有增加测试数据
预热、环境变量、连接、线程或缓存，也没有恢复直接注册最终 Tensor。

UCX 1.23 的 endpoint flush 覆盖现存 live lanes；尚在 wireup 的 lane
会要求继续 progress。这不保证提前触发以后才选用的协议、远端 key
解析或任意新目标连接，更不保证消除网络拥塞。已经完成连接准备时，
flush 可能立即返回。完整初始化时间及实际首轮吞吐都需要保留。

## Small Read 等待的进一步证据

重新解析已有完整核验产物中的 RDMA 统计，得到
[34 个诊断样本](data/2026-12-09-small-read-retransmission.json)：

| 客户端端口 `roce_adp_retrans` 增量 | 样本数 | GET 耗时范围 | GET 中位数 |
| --- | ---: | ---: | ---: |
| 0 | 13 | 34.40–39.18 ms | 36.20 ms |
| 大于 0 | 21 | 55.02–135.30 ms | 128.45 ms |

样本均为普通 Small、16 SU、双节点全远端、ready、首轮 profiling。
不同版本和节点分配混合在表中，不能当作同节点因果对照。计数覆盖整个
PUT/GET 用例及可能的宿主背景流量，不能直接归到某条 Read 或某个阶段。
当前统计说明慢样本与重传增长高度相关，尚未证明连接准备不完整导致重传。
不能再将全部等待笼统归为输出复制，也不能把本次 flush 候选描述为已修复丢包。

## 验证

- 本地完整 Rust：192 passed、4 ignored；格式和 compileall 检查通过。
- 本地 UCX Rust 类型检查通过，不覆盖 C shim 编译、链接及 RDMA 执行。
- 扩展重建后的 Python 全量为 **1,075 passed、35 skipped**，耗时 582.26 s。
  跳过项不算作实际 UCX/RDMA 验证。
- 原共享 worker 并发测试加入重复 flush，验证后续不同大小消息仍正确往返。
  新 UCX 回归检查未连接 endpoint、无效超时，以及远端不 progress 时的
  wireup 超时和清理；这两类测试需要实际 Linux/UCX 环境执行。
- 与 `7b2d73f` 的同节点首轮对照及双端 UCX 验证已提交，任务状态确认
  为 RUNNING，尚无本次候选性能结果；最终六组四轮关闭 profiling
  的验收尚未完成。普通 Large 双向 170 Gb/s、Small GET 超过 40 Gb/s、
  complex 同方向达到普通的 0.9 倍仍是最新验收目标。
