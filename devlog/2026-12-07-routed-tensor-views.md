# 保留路由后的 tensor 行视图

六组无采集测量中，complex Large 的 PUT 四轮为 15.81–16.92 秒，GET 为
5.28–6.57 秒。完整测量没有阶段采样，不能直接将这些时间归到某个内部函数。

源码核对确认一处额外 payload 复制：SimpleStorage 的路由先将 nested tensor
解成行视图并选取每个 SU 的行；原生存储适配层随后通过 `_pack_tensor_values`
和 `as_nested_tensor` 将这些行复制成连续列，之后原生发送快照再复制一次。
这次列拼接发生在 chunk admission 之前，临时内存也不受发送 chunk 预算控制。

## 改动

- 原生存储的 PUT 将选中的列直接交给客户端的内部列入口；公开的
  `Client.kv_batch_put` 仍接受原有 TensorDict 参数，控制面和路由保持不变。
- 对 CPU、同 dtype 和维度数且每行连续的 tensor 列，保留 NumPy 行视图和形状信息。
  行之间可以有间隙，允许空行、重复行和任意顺序，也可以来自不同分配。
- 原生批处理先核对每行长度，取得原有 chunk 额度后，将该 chunk 的行视图
  交给既有 `CopyExecutor`。复制完成前保留借用和 GIL，发送仍持有独立快照；
  PUT 返回后修改输入不会改变存储内容。
- 不支持上述视图布局的输入保留原转换；顺序 ZMQ 路径按原 chunk 边界编码。
  UPDATE 和 parser 的完成、错误及字段语义保持不变。

没有新增线程、连接或环境开关，没有调整 SU 数量、chunk、缓存或在途预算，
没有将任何工作移出 API 计时。判定来自实际行布局，不依赖用例名或硬件型号。

入口依次为 `NativePayloadTransfer._request`、`Client._put_columns`、`_prepare`、
`rust/python.rs::put_batch_impl` 和原有的 `PutRun::snapshot_sources`。
共享行视图只覆盖准备和快照阶段；不会将用户输入借用延长到网络传输阶段。

## 验证与限制

新增回归检查源内存共享、空行、重复与乱序读取、混合 dense/string 字段、输入
在 PUT 返回后的修改，以及总长度相同但行长度错误时必须在写入前失败。
相同测试支持 ZMQ 和可选 UCX 环境。性能复测仍关闭 profiling；新的 E2E 结果
尚未取得，不能将删除复制等同于已经实现吞吐目标。

本地 Rust 回归 174 项通过、4 项显式诊断忽略；完整 Python 回归 1,065 项
通过、28 项跳过。补充的最终行视图定向回归 4 项通过、2 项 UCX 测试跳过；
存储层专项回归 30 项通过、8 项 UCX 测试待 Linux 环境运行。
compileall、格式和静态检查通过。远端 UCX 回归与固定条件 E2E 均待完成。

此前[六组基线](2026-12-07-unprofiled-six-cases.md)保持原样。
