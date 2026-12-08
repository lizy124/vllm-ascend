# 05 过程与结果

## 1. 测试计划（执行前建立）

### 1.1 场景矩阵

| 场景 | 目的 | 与对照的差异 | 工具 | 轮数 | 有效性判据 | 通过标准 |
|---|---|---|---|---|---|---|
| S1 开池（pool） | 复验 12-04 池化链路 | 基准：`MooncakeHybridConnector` + `AscendStoreConnector(backend=mooncake)` | health.sh / probe.py / collect_metrics.sh | 3 次运行，1 次有效 | 16/16 健康 + proxy 8P8D + probe 落冷 P rank | AC1–AC5 |
| S2 关池（nopool） | 量化池化收益 | 仅 `--kv-transfer-config` 去掉 AscendStore | 同上 | 1 次运行 | 同 S1 | AC1、AC6 |

两腿一致项：镜像、权重、P/D 角色、DP8/TP1/EP8、端口、`--enable-prefix-caching`、probe/filler 文本。

### 1.2 A/B 分析口径

池命中以指标为准（master key_count、P 侧 external queries/hits、AscendStore load_keys），端到端时延只作参考。
冷 rank probe 是可对比项：同一 prompt、同为 P 冷 rank，差异只有“池读 22 keys” vs “全量重算”。

## 2. 运行索引

| 运行 | 场景 | 时间 | 机器 | 结果 | 说明 |
|---|---|---|---|---|---|
| [20261208_dsv41_pool_01](runs/20261208_dsv41_pool_01/README.md) | S1 开池 | 11:31 | 26/28 | 部分有效 | 真冷启动样本；probe 落热 rank，AC3 无效 |
| [20261208_dsv41_pool_02](runs/20261208_dsv41_pool_02/README.md) | S1 开池 | 11:36 | 26/28 | 无效 | 异步 filler 太短，probe 仍落热 rank |
| [20261208_dsv41_pool_03](runs/20261208_dsv41_pool_03/README.md) | S1 开池 | 11:37 | 26/28 | 有效 | 冷 rank P 7101 池读成立（22 keys / 2816 hits） |
| [20261208_dsv41_nopool_01](runs/20261208_dsv41_nopool_01/README.md) | S2 关池 | 11:51–12:00 | 26/28 | 有效 | 冷 rank 全量重算，无池指标 |

## 3. 结果汇总

### 3.1 就绪与冷写

- 16/16 端点 200，proxy `{"prefill_instances":8,"decode_instances":8}`（run_01/03、S2 均一致）。
- `master_key_count`：0 → 22（首个 2875 token prompt）→ 39（run_01 结束）→ 69（run_03 结束）。
- 池写入只发生在 28 侧 segment（`195.121.12.28:*` 有分配），26 侧 segment 分配为 0，符合 D 只消费的设计。

### 3.2 性能

| 指标 | 值 | 来源 |
|---|---|---|
| 真冷启动 3k prompt（2875 tokens） | **30.537 s** | run_01 |
| 同 prompt 第二次 | **3.030 s**（≈10×） | run_01 |
| 冷 rank probe（池读 22 keys） | **26.987 s** | run_03 |
| 冷 rank probe（关池全量重算） | **24.406 s** | S2 |
| filler 6035 tokens（S1，含 2176 本地命中） | 2.235 s | run_03 |
| filler 6035 tokens（S2，新实例无缓存） | 25.678 s | S2 |

### 3.3 池命中证据（核心）

| 指标 | S1（run_03） | S2（关池） |
|---|---|---|
| probe 落点 | P 7101（冷） | P 7101（冷） |
| P `ascend_store_load_get_keys_total` | **+22** | 无（connector 不存在） |
| P `external_prefix_cache_queries_total` | +2874 | +2874 |
| P `external_prefix_cache_hits_total` | **+2816** | **0** |
| 2816 的来源 | 22 × 128 完整 block，尾部 59 token 未覆盖 | — |
| `master_key_count` | 69（运行中） | 0 |

2816 = 22×128 与 12-04 的 2944 = 23×128 同构，证明冷 P rank 从池读取了完整的 KV block。

### 3.4 key 生命周期

| 时间 | master_key_count | evicted |
|---|---|---|
| 11:39:11 | 69 | 0 |
| 11:45:53 | 69 | 0 |
| 11:50:02（距最后写入约 12.5 min） | 69 | 0 |
| 11:51 停止 P 后 | **0** | 0 |

key 存活 ≥10 min（未触发 TTL `900000`），P 实例退出后归零，与“池 key 绑定生产者实例”一致。

## 4. 验收标准对照

| ID | 结论 | 证据 |
|---|---|---|
| AC1 | ✅ | run_01/03、S2 均 16/16 + proxy 8P8D |
| AC2 | ✅ | key_count 0→22→39→69；28 侧 segment 有分配 |
| AC3 | ✅（run_03） | P7101 load_keys 22、hits 2816；run_01/02 无效已记录 |
| AC4 | ✅（run_01） | 30.537 s → 3.030 s |
| AC5 | ✅ | 69 稳定 ≥10 min；停 P 后 0 |
| AC6 | ✅ 附限制 | 池读成立；开池 26.987 s vs 关池 24.406 s，端到端无收益 |
| AC7 | ✅ | 全程经 proxy；D 侧 load=0/PD 直传、禁止直连单 rank 已写入 01/04 |
| AC8 | ✅ | 每轮有身份/命令/raw/判定/复算方法 |

## 5. 结论

1. **26/28 双机 1P1D + mooncake 池化链路可用**：16/16 就绪、池写入、冷 rank 池读、key 生命周期与实例绑定行为均复现。
2. **池读功能成立但端到端无收益**：冷 rank probe 开池 26.987 s，关池 24.406 s（开池慢约 2.6 s）。
   说明池读省下的 P 侧 prefill 没有转化为端到端收益，D 侧接收/调度或池读本身的开销抵消了收益；与 12-04 的 25.81 s 现象一致。
3. **A/B 限制**：两轮为不同服务实例，S1 filler 命中 2176 本地缓存、S2 为 0，因此 filler 时延不可对比；冷 rank probe 是可控对比项。
4. **机器结论**：26/28 管理网互通、UBoE 地址同段、shim 可用，不需要 rootinfo 映射。

## 6. 偏差与意外

| 事项 | 处理 |
|---|---|
| 20:23 首次 stop 用 `pkill -f vllm` 自匹配，误杀 proxy、未停 D/P | 改用方括号模式 `[v]llm`，脚本固化为 `agent/stop_services.sh` |
| run_01 探针同步等待 filler，probe 落热 rank | 改为异步 filler；run_01 记为部分有效 |
| run_02 filler 仅 2235 tokens，0.8 s 时 P 已空闲 | 加长到 6035 tokens；run_02 记为无效 |
| 26 遗留模板含 `--no-enable-prefix-caching` 与 `VLLM_SERVER_DEV_MODE=1` | 本轮按 12-04 口径使用 `--enable-prefix-caching`，未启用 dev mode |
| 12-04 的 P 在 27，本轮改为 28 | 已记录为方案变更，配置除 IP 外保持一致 |

## 7. 现场状态（2026-12-08 12:02）

- 26/28 上 proxy、P、D、master 已全部停止；HBM 回落到约 4.8 GB/卡（基线）。
- 容器 `pd26-norootinfo` / `pd28-norootinfo` 保留，`/home/dsv41-pd/pd_26_28` 保留（含 pool/nopool 模板与 runs）。
- 宿主 rootinfo / hixlep / route.conf 未修改。
- 恢复方式：按 04 第 3 节选择模板后重新启动；当前生效模板为 nopool，恢复开池需先拷贝 pool 模板。

## 8. 未覆盖项

- memcache 后端、layerwise、SSD tier、MTP/offload。
- CI harness / nightly 接入（PR #24804 N5 等）。
- 直连单 DP rank 的破坏性复现（沿用 12-04 结论）。
- 多轮稳定性与并发压测；本轮每场景仅 1 次有效运行。
