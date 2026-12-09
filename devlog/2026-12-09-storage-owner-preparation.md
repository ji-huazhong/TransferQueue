# Tensor 行视图按存储所有者复用

状态：本地专项和完整回归通过；尚无此改动的 E2E 性能结果。

`transfer_queue/rust/client.py` 准备路由后的 Tensor 行时，原来为每一行
调用底层存储的 `data_ptr()`、`nbytes()`，再创建二元组查询已生成的完整
字节视图。共享同一存储的行也重复执行这些查询。

改为直接用持有的 `UntypedStorage` 对象作字典键。每个存储对象只在创建
字节视图时读取一次容量；各行仍按自己的 storage offset 和元素大小选择
字节区间。不同存储对象即使指向相同外部内存，也分别保留各自所有者。
仅在当前准备调用内复用，没有跨请求缓存或新增 payload 副本。

这是减少 Python/C 调用和临时元数据的局部简化。已核验基线的 Complex
Medium `python.prepare` 累计线程 CPU 约 75.6 ms，但它还包含类型检查、
shape、长度和其他列准备，不能把全部成本都算作本次可消除的工作。
数据内容、SU 路由、原生分块和快照、线程、注册与字节预算均保持不变。

新增验证覆盖空行、非零偏移、重复选择、独立存储、来自 NumPy 的共享
内存及输入所有者释放后的视图存活。既有跨分块往返继续检查 PUT 后修改
输入不改变存储值，以及重复/重排 GET 和额度归还。专项 **11 passed、
4 skipped**；跳过项要求真实 Linux/UCX。compileall、Ruff 和 diff 检查通过。

同一源码与已核对扩展的完整 Python 回归 **1,081 passed、35 skipped、
4 warnings**，685.66 秒。该改动仅涉及 Python，未改变原生扩展；已有
默认 Rust 191 passed、4 ignored 不等于此次双端 Linux/UCX 验证。
