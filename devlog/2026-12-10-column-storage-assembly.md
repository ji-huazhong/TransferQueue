# 在完整列解码时完成存储 Tensor 包装

状态：内部流程候选，尚无 E2E 数据。Python 存储专项 **44 passed、
14 skipped**，完整 Python 回归 **1,104 passed、36 skipped**；compileall
和差异检查通过。
本地不覆盖 UCX，不能用上一候选的远端结果代替本项验证。

字符串页面填充与复制协调锁已撤回。新的同节点六组首轮对照比较 `a696084`
与 `7f2edb4`，两者 Rust 产品源码相同，唯一产品差异为本文的 Python 包装
时机。两端已启动基线准备，尚无该组合的 E2E 结果。撤回后的组合已完成
Rust release **192 passed、4 ignored**，标准打包重建扩展后的原生与存储
专项 **49 passed、14 skipped**，完整 Python **1,104 passed、36 skipped、
4 warnings**，864.71 秒；compileall、格式与差异检查通过。

此前逐组解码已经能与其他组传输重叠，但普通 Tensor 转成存储接口要求的
nested Tensor，仍统一放在全部组完成之后。既有六组轨迹中，Complex Small
这段最终组装为 **21.606 / 1.291 ms**，对应线程 CPU **21.521 / 1.279 ms**，
区间内没有 GC。该范围包含 Tensor 包装和 TensorDict 构造，没有更细的
函数观测；差值不是已经证明可消除的开销。字符串物化与对象行包装的前轮
证据见[按分配回退的对照](2026-12-10-scoped-page-fill-fallback.md)。

本次将原有包装循环移入已有 `decode_group`，每个完整组解码后立即完成
相同转换，其他组可以继续传输。跨 endpoint 和普通传输也调用同一个解码
函数；最后只构造整个 TensorDict。没有增加选路判断、数据复制、线程、
连接、预算、预热或配置。转换仍使用原输出的视图，scalar、空行、变长行
和独立输出所有权保持不变；低层 Client 的 dense Tensor 返回约定未修改。

新增 `python.decode.storage_tensors` 区间覆盖实际包装；总 `python.decode`
仍包含它。包装失败沿用已有解码异常排空，不允许尚未完成的传输失去所有者。
现有专项覆盖 1 / 3 / 8 / 16 SU、重排行、重复行、空列、变长列、输出修改
与存储清理后的独立性；UCX 分支和取消／失败排空仍须在远端环境验证。

验收条件不变：同节点原六组、16 SU、双节点全远端、ready、资源及预算不变；
诊断首轮开启 profiling，完整结果释放计入 GET。不能只因最终组装缩短就
判定收益，必须检查逐组解码、复制与 Read 的重叠以及六组完整 PUT/GET。
正式验收仍是六组四轮、包含首轮、关闭 profiling。
