# 从变长列元数据提取逐行形状

公开 PUT 经由存储管理器提取字段 schema，成功后 `BatchMeta.add_fields`
再次提取 schema。此前两次都会对嵌套 Tensor 调用 `unbind()`，只为读取每行
形状就创建和释放整批 Tensor 视图；路由列准备还会单独创建所需行视图。

当前候选从 jagged Tensor 的公开 `shape`、`offsets()`、`lengths()` 生成
相同的逐行形状。存在 `lengths` 时使用实际行长，保留间隙；从符号维度
确定变长维的位置，支持转置。strided nested Tensor 继续按实际各行读取
形状，普通 Tensor 直接读取批次后的维度。所有 `per_sample_shapes`、dtype、
一维 Tensor 的现有 shape 语义及更新时机保持不变。

没有跨请求缓存，也不借用第一行形状代替其他行。没有修改路由、数据复制、
连接、线程、内存预算或控制器协议；该实现不依赖负载名称、行数或 SU 数量。

## 待验证的收益

本轮[六组同节点对照](2026-12-09-independent-object-columns.md)已经完成。
已校验双端归档、Python 观测脚本哈希、actor 完整导出及完整运行条件。
以下是基线的局部归因，**还不是候选性能收益或最终验收**：

| PUT 阶段 | 普通 Large | Complex Medium | Complex Large |
|---|---:|---:|---:|
| 两次形状提取合计 | 0.253 ms | 117.797 ms | 399.674 ms |
| 路由列准备 | 0.089 ms | 126.093 ms | 337.234 ms |
| 控制器更新通知 | 2.814 ms | 9.847 ms | 22.391 ms |

形状提取与路由准备是不同调用；控制器通知区间包含等待，不能解释为纯 CPU。
路由准备还包括对象字段解包，不能将整段归为嵌套 Tensor。该候选针对 Complex
PUT 的重复准备成本，普通 Large 仍需单独处理复制与发送流水线。共享资源及
六组完整调用共同决定是否保留后续优化，不能以一个区间下降替代吞吐验收。

测试保持原负载、16 SU、双节点全远端、ready，资源与预算不变。上述基线
开启 profiling，网卡为每节点 **8 × 200 Gb/s ConnectX-7 RoCE**；正式验收
仍要求六组四轮、包含首轮、关闭 profiling，GET 包含完整结果释放。

## 验证状态

相关测试 92 项通过，覆盖空行、转置变长维、带间隙布局、非连续底层存储、
lengths 构造、strided nested、普通 Tensor、一维 Tensor、对象字段和空批次。
使用匹配原生扩展的 Python 3.12 环境，全量 Python **1,088 passed、35 skipped**，
`compileall`、格式与静态检查通过。候选的双节点 E2E 验证尚未提交。
