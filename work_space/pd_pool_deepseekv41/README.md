# DSV4.1-Flash-1017 双机 1P1D + mooncake 池化复验（26=D / 28=P）

- 任务状态：已结束
- 验证结论：池化链路可用；池读成立但端到端无收益（开池 26.99 s vs 关池 24.41 s）
- 归档状态：未归档（工作目录阶段）
- 建立日期：2026-12-08
- 现场：26 = `195.121.10.26`（D / decode），28 = `195.121.12.28`（P / prefill）

## 这是什么

在 26/28 上复验 12-04 已在 26/27 跑通的 DSV4.1-Flash-1017 双机 PD 分离 + AscendStore(mooncake) 池化：
P/D 各 8 个 `vllm serve`（DP8/TP1/EP8，7100–7107），proxy 单入口 8200，mooncake master 在 `26:30050`。
本轮同时补一组**关闭池化**的同构基线（A/B），用于量化池化收益并排除本地 prefix cache 的干扰。

12-04 基线记录：[20261204_pool_watch_key_operations_runbook.md 第 8 节](../pool_ci/diagnostics/20261204_pool_watch_key_operations_runbook.md#L427)。

## 当前进度

- 2026-12-08 11:16：完成 26/28 现场侦察：两台 NPU 空闲、镜像一致、DSV4.1 权重 48 shards 完整、26↔28 管理网互通（0.1 ms）。
- 2026-12-08 11:23–11:30：创建容器、安装脚本、起 master/D/P/proxy，16/16 健康。
- 2026-12-08 11:31–11:50：S1 开池 3 次运行（run_01 部分有效、run_02 无效、run_03 有效）；key 生命周期采样完成。
- 2026-12-08 11:51–12:00：切关池基线 S2 并完成探针。
- 2026-12-08 12:02：停止全部服务，HBM 回落基线；结果已写入 05。
- 下一步：如需接入 CI（PR #24804 N5）或补 memcache/layerwise 场景，另立运行。

## 去哪读、去哪跑

| 主题 | 文档 | 内容 |
|---|---|---|
| 01 需求与方案 | [01_requirements_and_design/README.md](01_requirements_and_design/README.md) | 目标、非目标、拓扑、验收标准、风险 |
| 02 开发与 PR | [02_development_and_pr/README.md](02_development_and_pr/README.md) | 被测代码版本（纯验证任务，无 PR） |
| 03 验证脚本 | [03_verification_scripts/README.md](03_verification_scripts/README.md) | 配置、启动脚本、探针与指标采集 |
| 04 环境与操作 | [04_verification_env_and_launch/README.md](04_verification_env_and_launch/README.md) | 容器、挂载、启动顺序、就绪判据、停止恢复 |
| 05 过程与结果 | [05_verification_process_and_results/README.md](05_verification_process_and_results/README.md) | 测试矩阵、运行索引、结论 |

## 一句话结论

26/28 上 DSV4.1-Flash 双机 1P1D + mooncake 池化链路完整复现：16/16 就绪、冷写 22→69 keys、冷 rank P7101 从池读取 22 个 key / 命中 2816 token；
但池命中后端到端 26.99 s 反而略慢于关池重算 24.41 s，池化在本配置下没有收益。详见 [05 结论](05_verification_process_and_results/README.md#5-结论)。
