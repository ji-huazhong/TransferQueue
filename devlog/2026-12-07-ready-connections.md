# ready 连接模式的独立对照

用户明确要求测量 `connection_mode: ready`。本轮只改变这项启动策略，保留普通
medium、16 SU、两节点全远端、独立 writer/reader、四轮、每方向每轮
8,053,063,680 字节，以及原并发、缓存、chunk/inflight、软件和采集配置。
首轮和完整输出释放仍计入各方向速率。本对照不替换默认 lazy 模式的历史验收。

任务源码为 `8dfa2bc`，与上一轮 `779c4c9` 的 native 源码摘要、runtime 和运行代码一致；
期间提交只有文档变化。19 个部署文件中仅配置生成和配置生效断言变化，另核对了
节点数、每节点资源和完整性能脚本。不能把未来不同节点分配下的全部差异归因为 ready。

## 准备了什么

每个业务进程在 `tq.init()` 为全部已知物理 endpoint 准备已有的 payload 连接池，
各连接完成只读协议 ping 后才返回。同 endpoint 的 SU 仍共享池；不是全局一次
初始化便替其他进程建立连接。失败关闭已准备连接并报错，不静默回到 lazy。
ready 不提前传输业务数据，也不提前注册任意 shape 的最终结果。

```yaml
rust_backend: true
backend:
  storage_backend: SimpleStorage
  SimpleStorage:
    transport: ucx
    connection_mode: ready
```

## 计量边界

四轮吞吐继续来自原性能脚本。额外从实际 writer/reader 的 native trace 核对
`client.prepare_owner` 成功数量、准备发生在首次请求前，以及四轮内是否再次建连。
准备区间从第一个 owner 开始到最后一个 owner 完成协议 ping，不能累加并发 owner
的耗时代替墙钟时间。它不包括服务发现等其他初始化工作，不能标成完整 `tq.init()`。

上一组 lazy 首轮 PUT / GET 为 1.476101 / 1.298625 秒，43.65 / 49.61 Gb/s；
四轮均值为 86.14 / 99.40 Gb/s。[完整数据](data/2026-12-07-normal-medium-copy-boundaries.json)。
GET 的布局与连接准备并集为 689 ms：context 229 ms、worker 95 ms；8 次 endpoint
创建的库内执行合计 228 ms，末 endpoint 返回后首批控制消息全部完成还需约 109 ms。
这里有并发和嵌套，不能将所有区间相加。

进一步逐次核对，endpoint 创建成本并不均匀：首次约 98 ms，第三次约 112 ms，
其余大多很短；约 7.52 万次 minor fault 集中在首次。不能据“8 次创建”就声称
消除 7 次能省掉七成以上成本，也不能据现有事件断言全部 CPU 时间花在某一种锁上。
首次接收窗口准备和注册仍有约 146 ms；ready 的收益不能通过直接相减这些时间得出。

本轮结果待任务完成、四轮与双端归档核验后补充。当前没有 ready 性能达标结论。
