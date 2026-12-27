# P6-5 工程设计书

**当前决策为 HOLD。现役保留 P5-3。** [晋级报告](runs/p6-4/promotion/REPORT.md)已给出纯策略盲测，3 秒搜索仍待验收。本文只使用已落盘的历史统计、静态协议和源码，未读取进行中比赛的逐桌成绩。后文所有新接口、阈值、运行示例和资源预算都是施工建议。本次不执行发布、训练、对局或测速。

## 交付顺序与成功标准

1. 等本轮搜索结束，在原实现上完成证据复核并封存。通过后，先发布**原封不动的 P6-4 第 7,471 代**，提供 CPU 默认档和可选的原生 `adaptive3`。搜索验收未通过就保留 P5-3，研发仍可在隔离目录继续。
2. 研发先做一次固定权重的 C++ 收尾开关对照，限定 8,192 副和 144 局面。它成本低，能单独回答终结失误是否仍有净分空间。随后对**裸网络**续训至 8h，有条件延至 12h。收尾开关不进入采样、梯度、参考分布或续训主表。
3. 最后对冻结的最优合格裸网络试做离线搜索蒸馏。只有经过独立复核的改招才是正标签。所有开关组合均按新候选重新验证，不能相加三个实验的分数。

**冲顶目标**是 `classic_rob_v1`、FP32 纯策略、统一叫抢下对 PerfectDou-public（下称 PD）每席原分达到 +0.08 至 +0.12，三家等权达到 +0.22 以上。三家还包括 DouZero-ADP 和 DouZero-WP。目标按独立终测点估计判定并同时报告区间，声称“可靠超过目标”还需对应下界过线。发布相对进步与冲顶达标分开记录。

**统一计分**沿用 [SPEC.md §7](SPEC.md)、`ddz/train/arena.py` 的 `lineups`、`paired_score`。每副三席各正反两桌，取物理焦点席终分差之和除以 6。shared 加第 7 桌全外部对照，仅算角色替换。free 下本方原生叫抢加倍，公开对手沿用固定器。先在同副内平均三家，再按整副配对重采样 10,000 次，种子 2026，报双侧百分位 95% CI、分半及绝对差最大 1% 的带符号贡献，主分不截尾。双农每人原分为外部地主终分的负值除以 2，胜率差单位为百分点（pp）。单地主原分与单换地主相对控制桌的增量分列。自由叫抢的席位由策略决定，不借它归因固定角色。

## 一、P6 正式上线和发布机制

### 1.1 本次应当锁定的对象

| 角色 | 真实位置与身份 | SHA-256 |
|---|---|---|
| P5 原始冠军 | `runs/p5-2/p5-139533/policy_latest.pt`，仅是 v1 的 BASE | `722c89daceb06950c4c528f60e77c9fde161b7b1535809a4d27335868001624c` |
| P5-3 现役 | `runs/p5-2/release/active.json` 的 `policies[0]`，同目录 `<sha>.pt`，`ddz_team_v3 / large_v1 / 139533` | `e2d14a336250e8c64fde35579b6eb21d54f1b31e0c0ab0a23587c9c778d2ced4` |
| P6-3 原始锚点 | `runs/p6-3/cold/unified_v1/policy.pt` | `69a42e8b5aefa612ae9fa557bd8c876a0ee117ce8503c075351b95ff6f07092d` |
| P6-4 4h 候选 | `runs/p6-4/4h/rl/policy.pt`，`ddz_policy_v1.2 / unified_v1 / 7471`，部署 11,405,171 参数 | `3e8e23d1dc44709fc4242feb9563c24e80f1f4c96dc912524b6aaa2aa27b9d49` |
| 规则引擎 | `ddz._ddz_cpp`，取 [pure/protocol.json](runs/p6-4/promotion/pure/protocol.json) 的 `engine` | `f21ad7c57b7f254e9b07ec66f87a6e4329bcec586bfa3e4180ebd9105dc6803f` |
| 收尾及搜索二进制 | `ddz._ddz_search_cpp`，协议的 `closing`，P5-3 纯策略也依赖它 | `84867b89738c5419ef720edccb574df26d393bd2c9bc3aff319b88d9612cb01e` |

以上取自 [4h 终点摘要](runs/p6-4/4h/rl/summary.json)、[训练协议](runs/p6-4/4h/rl/plan.json) 和晋级协议。施工时重新计算实际字节摘要。勿用 1h 的 `29eb9cd673c3…`、父断点 `cb851811084a…` 或路径名替代 4h 身份。

### 1.2 现有代码为什么不能直接上线

| 位置 | 现有行为及后果 |
|---|---|
| `ddz/cli/recommended.py::{HOME,BASE,BASE_HASH,FORMAT,model_path}` | 根固定在 `runs/p5-2/release`。v1 必须匹配 BASE 摘要，模型文件名限制为 64 位小写十六进制。这项路径限制应保留。现役快照与原冠军摘要不同。 |
| `publish`、`check_trial` | 先加载原冠军，再硬要求 `ddz_team_v3`、代数 139533、`cover=='off'`，基座张量仅允许 `farmer_head.*` 改变。验收默认 B 为 BASE，free 要求 `per-seat`，每项 ≥10,000 副、≥2,000 重采样、CI 下限正、角色无显著负项，PLAY 改动另需 shared。对外部基线的 free 实际是 `A native, B fixed H>=4/6/7`，且跨版本的配对差需要两组原始赛果。不能把外测目录塞给 v1。 |
| `load_recommended`、`team_label` | 直接读 `actor.cover`，P6 的 `ddz/nn/export.py::PolicyOnly` 没有此字段，可能抛未捕获的 `AttributeError`。标签靠外挂头和 BASE 推断 P5-2/3。读取 v1 时只验模型、规则和 cover，没有复核发布报告与运行时收尾引擎。 |
| `ddz/cli/advisor.py::load_policy_from_path` | `recommended` 走上述路径。显式路径先 `torch.load(weights_only=False)`，仅专项 schema 走严格加载。普通策略走 `Model.load_state_dict(strict=False)` 再导出，缺键可能静默保留随机参数，缺文件还会直接造随机模型。P6 的部署包本来就剥离 critic 和 partner，必须在部署模型上严格加载。 |
| `tools/best.sh`、`advisor.bat`、`advisor_cv.bat` | bash 已设三个线程环境变量为 1，固定传入 `--arch large_v1 --search-profile none --device cpu` 再拼用户参数。bat 经 WSL Ubuntu 转发，视觉入口只前置 `--screen`。直接 Python 入口默认却是旧路径、`standard3` 和 `auto`。 |

复用 `ddz/train/arena.py::load_policy(path, device, expected_sha256=...)`。它读一次字节，核摘要后从同一 `BytesIO` 以 `weights_only=True` 解析，校验 `encoder_hash()`。普通策略用 `Model(ArchConfig(**raw["arch_cfg"])).export_policy()` 严格装载，旧队伍用 `CalibratedTeam.restore`。补做规则全字段、张量有限性、允许的架构和实际运行选项校验。**不能仅查架构名**，`configs/arch_unified_v1.yaml` 仍写 `hand_after_unified_v1`，4h 实际是 `hand_after_unified_counts`、`gru256_full`、768 维 8 个残差块。以被验收的完整 `arch_cfg` 为准。

### 1.3 发布协议 `ddz_advisor_release_v2`

新增独立目录 `runs/advisor/release/`。不迁写 v1 文件。将权重身份与部署身份分开，避免同一权重打开收尾时覆盖原证据。

| 路径 | 字段、约束及责任 |
|---|---|
| `active.json` | 仅含 `schema="ddz_advisor_release_v2"`、递增 `revision`、`active_id`、有序去重的 `previous_ids`（最多 2 个）、`p53_rescue_id`。ID 均为不可变发布清单字节的完整 SHA-256。固定救援槽独立于历史淘汰。 |
| `objects/<policy_sha256>.pt` | 按原字节复制，只接受校验过的部署包。禁止指向滚动目录、符号链接和调用方指定的任意相对路径。 |
| `releases/<release_id>.json` | `schema, kind, stage, created_utc, policy, runtime, evidence_sha256, gate_spec_sha256, reference_release_id, decision`。清单不含自己的 ID。规范 JSON 用 UTF-8、排序键、紧凑分隔、禁止 NaN 和重复键。 |
| `evidence/<sha256>.json` | 固化 `pure, search, latency, code, protocols, seed_registry, verification, risks`，各原始产物记相对路径、字节数、SHA-256，统计量保留未舍入值。附门禁版本、逐条结果和复核记录。启动只验小清单、证据摘要、运行依赖和权重，发布时全量复算。 |

`policy` 必填 `sha256, schema, arch, generation, total_rows, trained_rule, trained_rule_spec, encoder_hash`。类型和缺项严格检查。代数只用于同实验溯源，不跨架构排序。`runtime` 记录 `engine_sha256, closing_sha256, closing_mode, rocket_sha256, finish_guard, cover, profiles, inference_code_sha256`。每档记录设备、根精度、续打精度、watchdog、`profile_hash`、配置文件完整 SHA-256、时限和验证状态。CPU 纯策略不要求 CUDA。可选档失效时禁用该档并提示，不拖垮已验证的纯策略。

- `kind=unified` 只允许经该轮协议锁定的 `ddz_policy_v1.2 + unified_v1`。首发 `closing_mode=off, finish_guard=false, cover=off`，裸策略不依赖收尾，GPU 搜索另验二进制。拒绝把 `unified_v1_small`、全量训练 ckpt、P5 外挂头或错代数冒充候选。后续显式启用的证书模式见第三节，必须换发布 ID。
- `kind=legacy_team` 支持 `ddz_team_v3`。迁入现役时校验 v1 的 active、同名 `.json`、BASE 及现役摘要、规则、`cover` 和收尾实现，校验配置为 `certified_close=true, recapture=true, landlord_chain=2`。证据类型标 `legacy_verified`，仅可作为原现役或回退。保留 v1 的基座差异检查、`check_trial` 和 `landlord_chain>=3` 时的 `implementation_digest`，新发旧架构也要过 v2 新晋级门禁。P5 原报告中 free 12,288 副、shared 32,768 副、previous 24,576 副为历史证据，不能要求现场仍有全部旧训练目录。
- `decision` 取 `PASS | HOLD | FAIL`，只有 PASS 的候选和验证过的救援对象可被指针引用。SHA-256 防止误换、损坏和证据串包，信任根为受控的本地发布目录及预先承诺的摘要。能同时篡改指针和所有对象时，摘要本身不提供签发者认证。

**事务流程**。先在验收原代码环境封存报告和代码摘要，尤其 `runs/p6-4/promotion/analysis.py::pure/search` 会断言当前文件摘要，且会写出报告。随后才改发布入口。抽出无写入的验证函数，不从 `runs/` 动态导入脚本。发布时先离线验原始证据，再取 `FileLock('.publish.lock', timeout=0)`，核对预期现役 ID、revision 和证据摘要未变。首次无 v2 时，以 pure 协议钉住的 v1 active 文件摘要 `26f37e52c68b02ce8e337e26fd92b35d25dd9c95f27b845a8da73eb8785f683c` 作比较条件，先建救援对象，将其 ID 同时填入 `reference_release_id` 和 `p53_rescue_id`。向同卷唯一临时文件写对象并 flush/fsync，重新核 SHA、原子替换、严格 CPU 回读。先落证据和发布清单，最后调用 `ddz/train/champion.py::atomic_json` 切 active。已有对象必须重验，冲突即停。崩溃最多留下未引用对象。重发相同证据和配置返回原 ID。回滚按 ID 重验后只换指针，递增 revision 并保留历史。

**启动顺序**。读一次 active 快照，按当前、历史、固定 P5-3 救援、v1 只读清单、两个已钉住 BASE_HASH 的原冠军路径依次尝试，按 ID 去重。v2 指针损坏时仍可从 v1 定位 P5-3。旧队伍依赖错配就跳过，记录具体失败项、最终标签和摘要前缀。不可用时明确失败退出，不加载随机权重。显式指定文件错误直接报错。热重载先在 CPU 验证，校验失败保持原模型。新模型可用后再串行交接 GPU worker，启动异常保留可用 CPU 路径。模型降级与搜索降级分别显示。

### 1.4 可计算的晋级门禁

**证据分级**。原 [纯策略协议](runs/p6-4/promotion/pure/protocol.json) 预定两项主比较和 Holm 校正，未给出下面全部业务容忍度。以下为建议的内部发布标准，已知纯策略成绩后提出，应明示这一点。当前搜索仍按冻结协议分析，不因本设计重选牌或改样本量。对已经启动的验收保留原判定并另记 v2 复核结果，二者冲突时 HOLD。不得把事后标准写成预注册假设。

**PureEvidence**。从 `runs/p6-4/promotion/pure/{protocol.json,seeds.txt,paired.json}` 及 12 个 `{p53,p64}-{opponent}-{mode}` 目录重建。逐个运行等价于 `ddz/cli/arena.py::read_scores(replay=True)` 的核验，配合 `read_seed_file`、`_seed_hash`、`ddz/cli/compare_arena.py::_protocol` 与 `shared_roles`。两臂的对手权重、适配器、设备、FP32/最高矩阵精度、批大小、规则、引擎、叫抢和出牌控制器必须相同。收尾依赖按臂锁定。控制桌地主、重发和结算相同，轨迹差要披露。按 `analysis.py::load_raw/summarize/holm` 重算并比对，不信任手填 CI、`valid=true` 或一行 verified.log。

- 本轮 `n=20480, resamples=10000, bootstrap_seed=2026`，共 1,597,440 桌，12 份 `matches_sha256` 均须齐。`protocol_sha256=7cbdb82519c9e607bd16ac978a2605139531611c65151767f521d5b9b5921431`。种子文件摘要前缀 `a09ea4ca6782`，有序 8 字节大端列表摘要前缀 `721f2503083a`，使用时逐一核对协议的全长值。控制桌轨迹及结算差均为 0。
- `stats[mode]["equal/change/score"]` 等记录 `n,mean,ci95,sd,half,top_abs_1pct_contribution,p_greater,holm_greater`，仅校正族要求最后一项。角色胜率保存绝对值与差。所有数值有限、区间有序且计数与原始分组一致。版本差方向固定为候选减现役。

| 内部 gate 建议 | [已知盲测](runs/p6-4/promotion/REPORT.md) | 决策解释 |
|---|---|---|
| shared 等权差下界 > 0，且该项在两主项 Holm 校正后单侧 p < 0.05 | +0.19546 对 +0.17632，Δ +0.01914 [ +0.00604, +0.03226 ]，p=0.00520 | 出牌主门通过 |
| free 等权 Δ ≥ 0 且下界 > −0.020 | +0.65856 对 +0.63890，Δ +0.01966 [−0.00636, +0.04599]，p=0.06939 | 产品退步保护通过，不能宣称自由叫抢显著超越现役 |
| 两种协议下三家各自绝对净分下界 > 0，同协议三家 Holm p < 0.05 | shared 的 PD、ADP、WP 为 +0.05339、+0.20402、+0.32896，free 为 +0.47904、+0.70147、+0.79516，校正 p 均 ≤ 0.00030 | 绝对胜过外部对手与版本间进步分开 |
| shared 等权双农每人差和胜率差下界均 > 0，PD 双农两项点估计 ≥ 0 且原分下界 > −0.020 | 等权 +0.04004、+0.66895 pp。PD −1.01328、35.95703%，相对 +0.02954 [−0.00181, +0.05913]、+0.66895 pp [+0.20996, +1.12305] | PD 净多赢 137 副，原分仍跨零 |
| shared 等权单地主差下界 > −0.050。任一对手单地主差上界 < 0 或外部净分差上界 < 0，强制记录风险并进入人工复核 | 等权 +0.00208 [−0.03180, +0.03665]。PD 单地主 −0.06924 [−0.13350, −0.00586]，PD 整体 −0.00933 [−0.02983, +0.01081] | **已触发 PD 单地主风险**。前后半 −0.08496、−0.05352，尾部 1% 贡献 −0.06172。保留全量，禁止删高倍牌 |

角色复核项与硬拒绝分离。将上表风险、未经多重校正的性质及是否接受写入 `risks[]`，绑定证据 ID 和审批记录。无结论维持 HOLD。下一轮以缩小 PD 单地主损失为明确目标。三家等权改善 +0.01914 中双农贡献 +0.01335，单地主仅 +0.00035，混合 +0.00544。仅看合计会遗漏这项风险。

**SearchEvidence，尚未完成**。绑定 [search/protocol.json](runs/p6-4/promotion/search/protocol.json)、[scope.json](runs/p6-4/promotion/search/scope.json)、`games/{run.json,matches.jsonl}` 及完成后生成的 `verified.json, paired.json`。范围修改发生在第 11 个案例完成且尚未查看搜索分数时。原 780 个案例只取前 390 个，校验原协议 `39969de75c58…`、scope `ef46ec0545f7…` 及前缀 `cases_sha256=9670ba87d8e689b55efaf3879e79717db83dc22548d1ce6b63247f95190e2a0c`。不要求原版跑满 780 后才会写出的 `games/summary.json`。核对中断恢复的连续性、无半行、无重复、无换码，日志只作辅证。

| 字段 | 校验 |
|---|---|
| `blocks, tables_by_task, stats[*].n` | 180 core × 26 + 210 extra × 6 = 5,940 桌。direct 780 桌/390 副，shared、free 各 2,160 桌/180 副，focus 840 桌。PD 双农、WP 单地主各 60+210=270 副。focus 不并入等权。 |
| `candidate,reference,profile,engine,search,code,stream` | `ddz/cli/paired_search.py::verify_block` 逐桌回放，`block_scores` 重算。按物理席或角色分层、整副配对。direct 以两桌焦点分差除以 2。shared/free 每副只轮一个焦点，对每个版本单席与双席两桌的焦点分差除以 2，再取三家等权。direct 两版原生叫抢，free 外部固定，shared/focus 全员固定。两版同公开轮次同随机流，缓存命中另计。 |
| `stats.direct, shared/equal/change, free/equal/change, pair/perfectdou/change, pair_win_pp/perfectdou/change, landlord/douzero-wp/change` | 建议作为小样本退步检查。前三项任一 CI 上界 < 0 则 FAIL。三项同时点估计为负，或重点角色任一上界 < 0 则 HOLD。否则记录区间和原验收结论，不能用“未检出退步”宣称搜索显著增强。 |
| `latency.{candidate,reference}` | 每臂分开记录 `requests,cache_play,cache_bids,bid_requests,p50,p95,p99,max,late,fallback,partial,discarded,bid_late,bid_fallback,mean_worlds,switch`，另存合法率、模式直方图。非法行动、缺块、摘要错或真实调用超过 3,000 ms 一律 FAIL。正常负载候选要求 P95 ≤ 2,500、P99 ≤ 2,900 ms，普通及叫抢 late/fallback 为 0，partial 或 discarded 各自除以非缓存 PLAY requests，任一超 1% 则 HOLD。主表按历史 `>3000` 及另列保守 `>=3000` 计数，以更严者判定。 |

**LatencyEvidence**。固定 [144 局面](tests/fixtures/latency_classic_rob_v1.jsonl) 摘要 `7df7df21426592ea020c9be39b4af060a6b0de7bbe91662c9dbb7bfc7be29ee4`，使用 `ddz/cli/bench_latency.py::public_positions/latency`，调用方计时含 IPC。[同配置历史对照](runs/p6-4/4h/latency/comparison.json) 如下。

| RTX 5080 / adaptive3 | P50 / P95 / P99 / 最大，ms | 决策/s |
|---|---:|---:|
| P5-3 | 912 / 1,440 / 1,567 / 1,671 | 1.146 |
| P6-3 冷启动 | 350 / 566 / 646 / 704 | 2.934 |
| P6-4 4h | 286 / 457 / 506 / 510 | 3.625 |

三组各 136 次 rollout 满 128 世界、6 枚举和 2 采样残局，late/fallback/discarded 都为 0。0.35 s、2.5 倍适合作保守预算。4h 的实测 P50 比值约 3.19，吞吐比约 3.16。[独立 pilot](runs/p6-4/promotion/pilot/timing.json) 的候选 360 次非缓存出牌 P50/P95 为 293/451 ms，对照 394 次为 949/1,405 ms。它们只证明时延。当前搜索比较的是两版都搜，无法回答同一版开搜比关搜强多少。

**发布与对外声明分层**。内部推荐记录 `custody=local`，人类棋力和目标房间仍待验证。按 `SPEC.md` §7，正式档位还须每档 ≥10,000 次预热后单桌请求、合法率 100%，分空闲和规定负载、冷启动另列，覆盖高分支、强制过牌、余 12/14/16 张和故障回退。仅当部署代码与时钟边界相同，才复用合格的非缓存请求并补齐缺失分层，故障注入单独检查合法回退。144 局面只作回归。CPU 单线程建议 P50 ≤ 10、P95 ≤ 25、P99 ≤ 50 ms，尚无此 P6 版本实测。GPU 沿用上表 3 秒硬门。验收不齐时标 `pending`，不标正式。优先级为硬失败 > 证据未齐或风险待复核 > 全通过。正式切换需原搜索结论通过、两种纯策略协议门禁及两个正式档位均通过。外部正式声明还需独立保管盲牌。若宣称“搜索带来增益”，另需 ≥10,000 副同权重开关搜索的完整配对赛，区间下界 > 0。

### 1.5 实施接口和军师端行为

下表的新增名称是拟实现接口。保留现有调用方的返回二元组和 CLI 兼容性。

| 文件 | 动作 |
|---|---|
| `ddz/cli/recommended.py` | 保留现有 `publish/check_trial` 的 v1 兼容入口。新增 `validate_policy(actor,meta,spec)`、`policy_label(meta,stage,slot,key)`、`publish_v2(policy,*,evidence,expected_active,root=ROOT,dry_run=False)`、`rollback_v2(release_id,*,expected_active,root=ROOT)`、`resolve_release(device,root=ROOT) -> LoadedRelease`。`load_recommended` 包装为 `(actor,label)`。P5 调 `team_label`，P6 展示阶段、架构、代数、SHA 前 12 位、有效档位。 |
| 新 `ddz/cli/release_evidence.py` | `verify_pure(bundle)`、`verify_search(bundle)`、`verify_latency(bundle)`、`evaluate_gates(evidence,spec)`。只读原始记录，使用显式异常，禁止依赖可由优化模式跳过的 assert。命令设计为 `recommended verify-v2 / publish-v2 / rollback-v2`。先 dry-run 输出逐项结果，非 PASS 不切指针。 |
| `ddz/cli/advisor.py` | `main` 新增 `--gpu-search`，实现 `resolve_mode(args)`。默认 recommended、classic、CPU、none。显式 `--arch` 仅作一致性断言，允许 unified_v1。已知部署包及现有受支持训练包走 `arena.load_policy`，后者仅限显式调试。移除隐式随机和宽松加载。`run_advisor` 内的 `load_engine/reload_weights/analyze` 抽成可注入的 `AdvisorEngine`，`--check-model` 打印实际设备、模式、回退原因后释放资源。 |
| `tools/best.sh` | 保留解释器、路径检查、线程限制和 `DDZ_CHECKPOINT`。去掉硬传 arch、profile、device，交给 Python 单点解析。明确优先级为显式 checkpoint、环境变量、recommended。检测重复且矛盾的参数，避免靠“最后一个参数赢”。 |
| `advisor.bat`、`advisor_cv.bat` | 保留 WSL 参数引用、UTF-8、错误码、`DDZ_NO_PAUSE` 和 `--screen %*`。提示当前档位和 GPU 快捷方式，识别任意位置的 `--check-model`。提供两个 Windows 快捷方式目标分别为 `advisor.bat --gpu-search`、`advisor_cv.bat --gpu-search`，双击即开。原两个 bat 双击均为 CPU。 |
| `ddz/cli/vision.py::run_vision`、`ddz/vision/table.py::VisionTable.observe/command` | 实时模式加一个单消费者请求器与局面版本号。视频模式保留按帧同步、可复现的输出。 |

`--gpu-search` 展开为 `--device cuda --search-profile adaptive3 --watchdog`，手动完整参数仍可用。冲突的 CPU、其它 profile、`--no-watchdog` 明确报错。推荐档不叠加 `--farmer-cover`、`--finish-guard` 或 P5 专项覆盖。默认 CPU 路径不探测 CUDA、不创建搜索进程。两档都走 GRU 全历史、同一权重。GPU 不可用、设备已被独占作业占用或启动失败时明确显示降级。用协作式 GPU 占用锁协调将来的训练、评测和军师，旧程序未参与锁时不能据锁空闲推断设备可用。默认不开搜，不自动抢占、不杀其他作业。

- `configs/adaptive3.yaml` 为宽 12、64 世界一批、最多 128、`kappa=0.5,tau_b=0.9`，时间节点 2,000/2,650/2,850/3,000 ms。`profile_hash()=d3de9bfb12cba7d9` 是短配置标识，另锁 YAML 完整 SHA。`ddz/search/deadline.py::SearchPolicy.analyze` 的非 PLAY 只取根策略，唯一合法动作立即返回。GPU 正式档保持原生精度和路由，首发不换成四桌 FP32。
- `ddz/search/watchdog.py::TimedSearch` 要 CPU 权重，以 spawn 常驻子进程预热，`Queue(maxsize=1)`，仅支持单个同步调用，内部另留 10 ms。缺省 fallback 为 `legal[0]`。建议父端先计算同版本 CPU top-1 作 `fallback=`，不改正常 GPU 结果。将调用前的单调时钟作为时限起点，传绝对 `deadline_ns` 扣掉 CPU 和队列时间，保留最新完整决策。异常关闭 worker、提示 CPU 档，手动 `r` 再试。重载先验证 CPU 对象，排空在途请求后再换 GPU，避免新旧两份显存同时驻留。父端新路径另测端到端延迟。
- `ddz/vision/source.py::screen_frames` 按需请求一张新图。现有 `run_vision` 同步等待，10 FPS 下 0.35 s 可错过约 3 至 4 帧，3 s 可错过约 30 帧。保留 `observe` 两帧稳定、手牌核对和 `ready/advised` 去重。捕获和状态机留在主线程，截取不可变 `(deal_id,revision,phase,seat,hand,public,hist,mask,legal.raw,model_id)` 快照，单独一条线程串行调用同一 worker，至多一个在途加一个最新待处理。相同快照只派一次。撤回、暂停、重置、重发、换模型、提示消失、手牌不符均使结果失效，重新稳定后允许再派。消费前复核当前快照与合法动作，过期静默丢弃。禁止按帧并发推理或回写玩家动作。
- 实时建议时限以首张有效提示帧计，预留 200 ms 显示与输入余量，超过可用预算只显示仍有效的 CPU 结果。不能把识别到的时钟位置当成可靠剩余秒数。分开记录取图、稳定等待、识别、队列、推理和显示耗时。CV 缩短时限须另标，不能套用原生搜索的净分。退出回收线程、管道和子进程。

**首发操作顺序**。建议在 `ddz/cli/recommended.py::main` 中增加以下子命令，旧式参数仍转交 v1。示例仅定义未来接口。将 `BUNDLE` 指向封存的证据索引，内部列出 pure、search、latency、风险复核和门禁规格文件及其摘要。首次 `EXPECTED` 取上述 v1 指针摘要，后续取 `revision@active_id`。校验成功返回 0，证据未齐返回 2，校验失败返回 1，两个非零分支都禁止更新 active。

```bash
python -m ddz.cli.recommended verify-v2 --policy runs/p6-4/4h/rl/policy.pt --evidence "$BUNDLE"
python -m ddz.cli.recommended publish-v2 --policy runs/p6-4/4h/rl/policy.pt \
  --evidence "$BUNDLE" --expected-active "$EXPECTED" --dry-run
# 两步均通过并确认同一证据摘要后，移除 --dry-run 提交
bash tools/best.sh --check-model
bash tools/best.sh --gpu-search --check-model
# 仅在回退演练或正式回退时执行，CURRENT 为切换后的 revision@active_id
python -m ddz.cli.recommended rollback-v2 --release-id "$P53_RESCUE_ID" --expected-active "$CURRENT"
```

### 1.6 发布验收测试清单

- [ ] `tests/test_recommended.py` 保留 `test_recommended_integrity_and_fallback` 等 v1 夹具，新增两架构发布、无 cover、counts 与旧头同名异构、错规则/编码/代数、缺键、多键、NaN、错误依赖、路径穿越、坏权重和坏清单。验证当前损坏→上一版→固定 P5-3→原冠军→明确失败。
- [ ] 新 `tests/test_release_evidence.py` 用小型合成簇加伪造汇总，逐项破坏 seed 顺序、权重/对手、控制器、设备、CI、Holm、角色符号、重放、scope、缓存和时限字段。验证 focus 污染、390/780 混用、只有 pilot、搜索未完成、风险未签收均不能切换。
- [ ] 新 `tests/test_advisor_release.py` 验证中途写失败、并发发布锁、过期 revision、同权重不同配置、幂等和回滚。mock CUDA 不可调用，确认默认 CPU，显式和推荐路径在相同合法集上输出一致。用 `ddz/cli/check_advisor.py::check` 复核重发、加倍、三角色及全历史。
- [ ] `tests/test_deadline.py` 和 `tests/test_vision.py` 用假时钟和慢 worker 验证未就绪、超时、迟到消息、合法 CPU 回退、暂停撤回、换局、无重复建议、失效后重新派发、退出清理。用假解释器检查 bash 参数，Windows 验收两入口 × 两档及路径含空格、错误码与免暂停。

## 二、4h → 8h → 12h 裸策略续训

### 2.1 先还原轨迹，再定实验

用 [4h/eval/paired-shared.json](runs/p6-4/4h/eval/paired-shared.json) 的 `8192.stats` 还原 PD 的 1h 结果，用 [4h/RESULTS.md](runs/p6-4/4h/RESULTS.md) 复核其余配对差。1h 原报告的 +0.16741 和 PD +0.01908 仅有前 4,096 副，不能与 4h 全量直接相减。下表除 free 用 4,096 副外均为同序 8,192 副。

| 纯策略指标 | P6-3 冷启动 | P6-4 1h | P6-4 4h | 4h − 1h |
|---|---:|---:|---:|---:|
| shared 等权 | +0.15663 | +0.16071 | +0.18129 | +0.02058 [+0.00701, +0.03437] |
| shared PD | +0.01841 | +0.01357 | +0.04403 | +0.03046 [+0.00844, +0.05223] |
| shared ADP | +0.16237 | +0.17568 | +0.17922 | +0.00354 |
| shared WP | +0.28910 | +0.29287 | +0.32062 | +0.02775 |
| free 等权 | +0.58554 | +0.59326 | +0.62975 | +0.03649 [−0.00219, +0.07665] |
| PD 双农胜率 | 34.42383% | 34.81445% | 35.52246% | +0.70801 pp [+0.13428, +1.28174] |
| PD 双农每人原分 | −1.06067 | −1.03564 | −1.02185 | +0.01379 [−0.01905, +0.04663] |
| PD 单换地主 | +0.11621 | +0.07935 | +0.11450 | +0.03516 [−0.04151, +0.10962] |
| WP 单换地主 | +0.81909 | +0.81567 | +0.88403 | +0.06836 [−0.01367, +0.15576] |

PD 续训三小时的净增可拆成单地主 +0.03516/6 ≈ +0.00586、双农 +0.01379/3 ≈ +0.00460、其余四桌约 +0.02000。混合桌约占 66%，两种农民席与地主都可能变化。双农净多赢 58 副，原分增量前后半却为 −0.01025、+0.03784。不能为追胜率砍掉陌生搭档桌，也不能牺牲地主。开发牌 PD 对 P5-3 的优势 +0.03379 在盲牌上变成 −0.00933，且盲牌 PD 单地主不利，故主实验增加 PD 对手暴露，同时保留单地主和混合桌。

按 1h→4h 斜率粗算，PD 每小时 +0.01015、等权 +0.00686。直线外推 8h 约 +0.0846 / +0.2087，12h 约 +0.1252 / +0.2362，仅用来安排观察点。以 4h 为起点，等权 +0.22 还差 +0.03871。若 ADP/WP 完全不变，即使 PD 达 +0.12，等权也只有 +0.20661。PD 到 +0.08 / +0.12 时，ADP 与 WP 仍需平均各进步约 +0.04008 / +0.02008。故不建议把多数更新都压给 PD。

**训练日志核算**。流式检查 [rl/metrics.jsonl](runs/p6-4/4h/rl/metrics.jsonl) 的 7,471 行连续代号，前 156 代为 critic，耗时 205.37 s。PPO 从 157 开始，按 [rl/diagnostics.json](runs/p6-4/4h/rl/diagnostics.json) 的首末代分桶，均值按代，避免跨时点的完整代被重复分配。

| 代号 | 熔断/代数 | value loss | PPO KL | clip 比例 | 当前→冷启动 PLAY KL | 归一出牌熵 / 叫抢熵 |
|---|---:|---:|---:|---:|---:|---:|
| 157–1,997 | 23/1,841 | 0.82097 | 0.000658 | 0.860% | 0.01554 | 0.09987 / 0.13327 |
| 1,998–3,811 | 33/1,814 | 0.80695 | 0.000906 | 1.199% | 0.02719 | 0.09899 / 0.13166 |
| 3,812–5,622 | 21/1,811 | 0.79054 | 0.000656 | 0.913% | 0.02827 | 0.09838 / 0.13118 |
| 5,623–7,471 | 7/1,849 | 0.77944 | 0.000366 | 0.526% | 0.02553 | 0.09789 / 0.12959 |

- 全部 PPO 为 14,402.976 s、8,426,880 桌、203,534,023 行、204,311 步，熔断 84/7,315。含预热的断点计数为 8,606,592 桌、207,877,675 行、208,679 步。新增三小时前 600 代对末 600 代，平均 KL 0.000914→0.000317，clip 1.190%→0.450%，熔断 12→2，预裁剪梯度范数 0.321→0.350。更新缩小与退火一致，不能据此断定梯度耗尽或仍能线性提高棋力。
- `ddz/train/learner.py::cold_penalty` 对每个状态求全合法动作 `KL(π当前 || π参考)` 后按阶段加权，训练均值含强制动作。PPO 的 `approx_kl` 是相对本代采样行为的另一指标，单个小批次 >0.015 时拒绝该步并终止余下更新。留出集用冻结局面、去强制动作、分别算两个方向，三个指标不可互换。
- [drift.json](runs/p6-4/4h/rl/drift.json) 与 [audit.json](runs/p6-4/4h/rl/audit.json) 中，98,896 个出牌状态的冷→RL KL 为 0.02345→0.038164，4h 逆向为 0.035098，首选变化 4.17%→5.142%，教师一致 91.22%→90.92%。28,775 个叫抢状态 KL 0.00790→0.00795，熵 0.12956→0.12972。队友动作预测 76.93%→76.91%，关键牌联合预测 52.03%→52.64%。相对冷启动 L2 变化为历史 27.92%、主干 11.30%、出牌头 3.65%。大部分策略仍稳定，表示层已经明显移动。
- [P6-3-RESULTS.md](P6-3-RESULTS.md) 的一次失败提供了上界警告。出牌 KL 0.4945、改招 17.60%、叫抢熵降至 0.0507，统一和自由等权分别掉 0.0747 和 0.1371。不能用低单代 KL 替代累积漂移和对局止损。

### 2.2 锚点与学习率

**主线 A 持续锚定 P6-3，放松出牌 β 到 0.018，叫抢 β 保持 0.09。** 固定参考使两阶段累积偏移可比。对最后一小时的同一 PLAY 分布，旧惩罚每状态约 `0.025×0.02553=0.000638`，新值约 `0.018×0.02553=0.000460`，下降 28%。相同惩罚量对应 KL 约 0.03546，即约多 39% 空间。该换算仅比较同一分布下的局部代价，实际 KL 需要复测。叫抢对应约 `0.09×0.00812=0.000731`，继续保留约束。

**备线 B 只在 A 停滞时对照**。把出牌参考更新为冻结的 4h 策略，`beta_play=0.025`，叫抢仍按冷启动 ×0.09。起点出牌正则成本约归零，可减少对已学会的新动作的惩罚。缺点是从原冷启动积累的 0.03816 不再受同一损失直接约束。连续换锚的 KL 不能相加，也不保证全局上限。全阶段换锚还会把叫抢约束一起清零，当前叫抢稳定，没有这个必要。

现有 `Learner.update(reference=...)` 只支持一个参考。B 需在 `reference_log_probs` 计算后用 `torch.where(play[owner],ref4_lp,cold_lp)` 合成同序合法动作的参考，按整行切，不混合 logits。先验证 CSR、归一化、冻结及显存，记录 `kl_ref_play` 与独立 `kl_cold_play`，不能沿用旧名称误报。若 A 相对 4h 的 8h 等权增量 < +0.005、PD 增量 < +0.010，且漂移和角色均安全，允许从 4h 开一条 2h 备线。与 A 的 6h 端点同预算同阵容、同初始 RNG 和相同发牌前缀，另报相同完整轮数的对照，避免额外前向造成吞吐偏差。仅当 B−A 等权 ≥ +0.010、PD ≥ 0、两项角色保护通过且累积漂移过门，才延至 8h 独立复核。否则停止。预算不足则跳过 B，绝不在主线中途偷偷换锚。

| 主线参数 | 4h → 8h | 8h → 12h |
|---|---|---|
| 时间 | 以父端 `seconds` 为零点新增 14,400 PPO 秒 | 合格 8h 实际端点起再加 14,400 PPO 秒 |
| 学习率 | 前 300 s 从 8e−6 线性到 1.6e−5，余 14,100 s 余弦降至 7e−6 | 前 300 s 从 7e−6 到 1.1e−5，余下余弦到 4e−6 |
| `beta_play / beta_bid` | 0.018 / 0.09 | 0.018 / 0.09 |
| `entropy_coef / partner_loss_coef` | 0.004 / 0.020 | 0.004 / 0.020 |
| 其它 | 继承 4h 的有效 cfg 和 `mask_value=True` | 同左，禁用在线搜索、收尾掩码和额外监督 |

用代开始前 `t=elapsed-parent.seconds`，线性段 `lr=start+(peak-start)×t/300`，之后调用原 `cosine_rate(t,300,14400,peak,final)`。每段仅一次平滑升速，峰值比旧 2e−5 低 20% / 45%。6h、10h 暂停不能重启曲线。预热、保存和外测不计 PPO 时钟。原 `configs/local_5080.yaml` 的 lr 2.5e−4、kl_stop 0.02 会被覆盖。保留 1,152 桌/代、2 epochs、逻辑/微批 2,048 状态、131,072 动作上限、clip ε=0.15、KL stop=0.015、adv RMS EMA=0.99、adv clip=6、grad norm=1、AdamW 衰减 1e−4、value/belief=0.5/0.1、score_scale=16、BF16、禁 compile。显存预留沿用进程上限 72%，4h 续段峰值 9.21 GiB。训练与外测分时独占。

### 2.3 三轨阵容与时间成本

保持 `ddz/cli/train_unified.py::schedule` 的 18 桌循环、PID 0 学习/PID 1 冻结、每代只选一个冻结对手。`i%3=0` 为全自博弈，1 为本方两席，2 为本方单席，各 384 桌。混合桌各有 192 桌统一、192 桌自由，三焦点各占 1/3。`shared_slots` 对 `i%6 in {1,2}` 生效，`MixedCollector.games` 收集后通过 `exclude_fixed_bids` 移除固定叫抢行，再做优势和参考计算。沿用 `collect_stats` 的阵容断言。保留 `ddz/nn/partner.py::partner_targets` 的同局同重发限制，外部搭档未记录的意图不能当成真标签。

只替换新阶段的对手轮换。新 12 代从 `generation-parent4.generation-1` 取模，8h→12h 连续推进。循环为 `PD, p5-3, ADP, WP, PD, p5-157241, p5-3, ADP, PD, WP, p5-3, p5-139533`。PD 和 p5-3 各 25%，ADP、WP 各 16.67%，两个历史冠军各 8.33%。这些是代数或混合桌权重。PD 实际坐席的桌数占总桌约 16.67%，不会把同代自博弈也记作 PD 对局。

| 新增三小时按 `opponent` 分组 | 代数 | 耗时 s/代 | 本方实际双农 | 本方实际单地主 |
|---|---:|---:|---:|---:|
| perfectdou | 913 | 4.287 | 106,211 | 127,559 |
| p5-3 | 912 | 1.942 | 117,176 | 116,633 |
| douzero-adp | 912 | 1.357 | 106,456 | 127,399 |
| douzero-wp | 912 | 1.341 | 105,927 | 127,086 |
| p5-157241 | 912 | 1.451 | 122,280 | 111,310 |
| p5-139533 | 913 | 1.460 | 122,732 | 111,802 |

这里把 `seconds[g]−seconds[g−1]` 归给第 g 代。PD 消耗 3,914.02/10,802.67 s，即 36.23%，对 PD 的实际双农/单地主占全部桌的 1.68%/2.02%。其余五种也计入后合计 680,782 / 721,789，约 10.80% / 11.45%。轮换名指同代混合桌的冻结对手，历史冠军和三家公开模型分开统计。

按上表加权，平均每代从 1.973 变为 2.250 s，PD 时间份额约 47.6%。新 4h 约 6,401 代、737 万桌、1.78 亿行，比原配比约少 12% 总代数。PD 代数约 1,600 对原配比约 1,217，同墙钟多约 31%。按条件频率不变估算，PD 双农约 18.6 万桌、单地主约 22.4 万桌，约占所有桌 2.52%/3.03%。每 120 代输出按对手和叫抢拆分的实际计数、耗时与每小时行数。若连续两个窗口 PD 双农 <2.0% 或单地主 <2.4%，先查轮换、地主率和日志口径。自然发牌前锁定阵容，严禁按地主归属、倍率或胜负重抽。

### 2.4 断点、种子与可重复施工步骤

**先改入口，再执行。** 现有 `run` 对 paired 超过一小时设限，`--extend-from` 只接受 `--hours 4`，`extension_source` 强制 3,600 至 3,660 秒的一小时父本，且比对旧协议。直接传 8/12 会失败。`ddz/train/distill.py::initialize` 要求配对的 `policy.pt + critic.pt`，4h 的配套训练状态在 `resume.pt`，故不能把 `--start` 指向 4h 目录。

1. `ddz/cli/train_unified.py` 保留旧路径，新增 `--protocol p6-5-a|p6-5-b`、`--parent-run PATH`、`--target-hours 8|12`、`--pause-at-hours 6|10`。新增 `read_parent(folder,expected_version)`、`continuation_rate(t,phase)`、`save_milestone(tag)`。`--start` 仍为冷启动，`--parent-run` 指向上一个完整终点，`--out` 必须是全新目录。暂停点是执行参数，不改变计划摘要。同段 `--resume` 仅恢复子目录，目标和父本从冻结计划读回。旧 `--smoke/--extend-from` 与新路径互斥。
2. 首次锁定父本 `runs/p6-4/4h/rl/{plan.json,summary.json,metrics.jsonl,resume.pt,policy.pt}`，记录各自完整 SHA。已有 `version=p6-4-v2`、入口代码 `38973dac0000…`、日志 `33e594a3759d…`。4h 的 `resume.pt` 摘要需在施工前计算，不能从父本字段猜。验证规则、架构、冷启动和原 critic、所有冻结对手、训练依赖、engine、表数、offset、plan 和日志尾。只允许版本化变更列表里的入口、轮换、β、学习率及时间预算变动，分别保存父子代码摘要。若 B 才需要改 learner，单列代码变更及等价验证。
3. 以 `ddz/train/checkpoint.py::load_checkpoint` 严格还原 83 个参数张量对应的 AdamW 状态、训练头、优势 RMS、CPU/CUDA RNG、shuffle RNG，另还原 `extra.sample_rng`、`steps,seconds,warm_end,value_seconds,log_bytes`。校验 `saved.training_plan` 及 `extra.plan`，确认导出策略与父 `policy.pt` 逐张量相同，再调用 `learner.configure_plan(new_plan)`，显式回写 cfg 两个 β 及辅助系数。每代给 `Learner.update` 传实际 `learning_rate`，不依赖 `decay_gens`。首次代号 7,472，actor_step 7,316，首个 episode_id 8,606,593。无第二次 critic 预热或百代 warmup。
4. 保留原 900 s 滚动保存，另在跨过每 7,200 s 后首个完整代保存不可变里程碑，包含恢复包、导出包、日志长度/摘要、审计和计划。先复制父日志，恢复只截去**子日志**超出提交边界的尾巴。将 checkpoint、日志截点和导出放在同一代目录，最后原子更新已提交代号。重启确定从哪一代开始，不允许父目录与输出目录相同。故障处理只回滚到最近完整里程碑。
5. 新增 `ddz/cli/audit_unified.py::compare_snapshots`，使用同一组非强制公开状态，重建全合法动作概率，报告 cold↔当前、4h↔当前、备线参考↔当前、首选翻转、阶段熵、教师一致、队友准确率。队友头从恢复包读，绝不装入部署包。旧 `drift(model,initial)` 只算参数 L2。若原扩展集的逐状态清单或生成参数不能找回，先另冻一套验证牌重测 cold 和 4h，记录新基线和样本数，禁止靠凑齐 98,896 个状态声称复现。
6. `tests/test_unified.py` 扩展现有 `test_balanced_rotation_and_warmup`、`test_extension_keeps_original_protocol_and_time_origin`、`test_cold_reference_cache_and_kl_direction`。覆盖两阶段边界、错误父摘要、失配训练头、日志短缺、恢复后首代 LR/RNG/牌号相同、12 代阵容、B 的两类参考不混用、固定叫抢全剔除。`tests/test_resume.py` 增加中断尾行和上次提交点恢复。

**未来命令模板**。下列训练选项须按上表实现。每个暂停点独立放行，禁止串联成无人值守长训。

```bash
P53=runs/p5-2/release/e2d14a336250e8c64fde35579b6eb21d54f1b31e0c0ab0a23587c9c778d2ced4.pt
python -m ddz.cli.train_unified --protocol p6-5-a --p53 "$P53" \
  --parent-run runs/p6-4/4h/rl --out runs/p6-5/a8/rl --target-hours 8 --pause-at-hours 6
# 6h 通过后，按子计划恢复
python -m ddz.cli.train_unified --protocol p6-5-a --p53 "$P53" --out runs/p6-5/a8/rl --resume
# 8h 放行后另建阶段
python -m ddz.cli.train_unified --protocol p6-5-a --p53 "$P53" \
  --parent-run runs/p6-5/a8/rl --out runs/p6-5/a12/rl --target-hours 12 --pause-at-hours 10
# 10h 通过后，同上恢复 a12/rl
```

**分区台账**。增加 `ddz/train/seed_registry.py::reserve_range/validate_disjoint` 和相应边界测试，登记 `purpose,scheme,master_seed,start,stop,source_sha256,ordered_seed_sha256`。区间均左闭右开。`ddz/train/league.py::deal_seed(4242,id)` 将 62 位 ID 置换到高两位 `01`，同 master 下先查输入 ID 交集。换 master 不保证互斥。硬编码高位分区与置换前的 offset 要分别查。

| 用途 | 已核代码、现存范围、新规 |
|---|---|
| 历史训练 | `ddz/cli/distill_search.py::training_seeds` 为 `2^50+i, i<2^48`。`ddz/train/league.py` 的 P5 为 `2^57+episode_id`。`ddz/train/distill.py::seed` 的 search/validation/train/refine 为 `2^58+k×2^40+i`，k=0…3。`ddz/cli/cooperation_data.py::training_seed` 在农民/地主侧用 `2^58/2^60+i, i<2^48`，前者覆盖上述四个命名段。`ddz/cli/auction_data.py::training_seed` 用 `2^59+i, i<2^48`，与早期非 paired PPO 起点相同。这是代码可重叠范围，不能推断历史文件每一副都重合。 |
| 正式 PPO | `OFFSET=2^59`，`PAIR_OFFSET=2^59+2×2^56=720575940379279360`，`SMOKE_OFFSET=2^59+3×2^56`，各段上限 `2^56`。A 延续 PAIR_OFFSET，下一输入为 `PAIR_OFFSET+8606592`，id 与 episode_id 差 1。B 共用 A 的训练前缀仅作受控对照，不把 A 和 B 数据合并成两倍样本。 |
| 新蒸馏 | 在已查代码未分配的 `2^61+k×2^40+i` 登记 k=0 吞吐试采、1 训练、2 标签验证、3 留出漂移备用、4 未来在线试验，`0≤i<2^40`。复用 `deal_seed(4242,...)`，不要简单给旧 `distill.seed` 增加第 5 个枚举。不同分片由中心登记连续、不重叠的 i 区间。 |
| 开发与测速 | `ddz/train/arena.py::DEV_BASE=2^63`，高位 `10`。现有 shared 在 `DEV_BASE+610000000000+[0,8192)`，free 取前 4,096。快测固定使用前半，完整复赛才合并后半。旧后半已经看过，始终标 dev。建议另登记 `DEV_BASE+650000000000+[0,8192)` 作最后一次开发确认，启动前与已有 arena 元数据逐项排重。 |
| 已用留出牌 | `runs/external-18def9e/seeds.txt` 16,384 副，`runs/p6-4/promotion/pure/seeds.txt` 20,480 副，`promotion/search/protocol.json` 780 副均为高位 `11`，整份原搜索列表作废，含范围修订未用的后半。`promotion/pilot/protocol.json` 的 6 副在 `10`。本次对上述四组、144 个测速种子和 8,192 个开发种子做了轻量集合核对，六组两两交集均为 0。 |
| 新盲测 | 按 `ddz/cli/arena.py::read_seed_file` 约束，由独立保管者用 `3×2^62+secrets.randbits(62)` 无放回生成，拒绝所有已用和预留 ID，另为搜索生成独立牌和独立 stream。锁文件字节与有序种子两个哈希，候选、现役、三家和两协议共享同一纯策略列表。只向评测器开放，禁止进教师、调参、抽局面或选模。一次揭盲后整批作废。无第三方保管时标本地盲测。 |

### 2.5 止损、复赛和封版

每阶段用同一批牌对 4h 裸策略配对，10h/12h 同时对 8h。旧 4h 如需取前半，从已验证的 8,192 簇按原顺序切前 4,096，重新计算基准向量，不能把 8,192 的摘要和 4,096 对齐。代码、适配器或批协议变动使 `compare_arena._protocol` 失配时，在同实现重跑对照，禁止删掉不一致项。基准与候选同一批大小。快测每回 3×7×4,096 = 86,016 桌，另做 free 时增加 73,728 桌。开发命令例为单家单协议，另两家替换对手和设备，PD 为 CPU、ADP/WP 为 CUDA。

```bash
python -m ddz.cli.arena --a "$POLICY" --opponent perfectdou --mode shared \
  --offset 610000000000 --num-seeds 4096 --fp32 --device cpu \
  --batch-seeds 256 --threads 8 --perfect-workers 8 --resamples 10000 --out "$NEW_DIR"
python -m ddz.cli.arena --verify "$NEW_DIR"
```

| 时点 | 预定动作和判据（新建议） |
|---|---|
| 每 120 代 | 非有限值、错牌号、重复种子、漏桌、非法动作立即停。滚动 600 代熔断率 > 3% 或有效更新行占比 < 98% 持续两个检查窗口时暂停。检查 `max_batch_kl`、实际 LR、显存、对手分布，禁止自动重启改参。 |
| 6h / 10h | 保存并退出训练，跑 4,096 副 shared 与固定漂移审计。相对段首等权 Δ < −0.020、PD Δ < −0.035、PD 双农原分 Δ < −0.050、胜率 Δ < −0.8 pp、PD 或 WP 单地主 Δ < −0.10 任一触发警报。若该项配对 CI 上界 < 0，或等权与 PD 同时触发则止损。孤立且跨零的警报仅加看开发后半，完整样本仍越线即停。不反复换种子。 |
| 每个里程碑 | 冷→当前 PLAY KL 期望 0.05–0.09，>0.12、非强制首选翻转 >10%、叫抢 KL >0.025、叫抢熵 <0.110 或队友动作准确率 <75% 即暂停。低于目标 KL 但净分上升继续，不为追 KL 放松门禁。 |
| 8h | shared 完整 8,192 + free 前 4,096。相对 4h 等权 ≥+0.010 或 PD ≥+0.020，且另一项不负、free ≥−0.015、PD 双农原分 ≥−0.015、胜率 ≥−0.3 pp、PD/WP 单地主差均 ≥−0.05 且无显著退步，才允许 12h。两目标已达且安全则直接冻结。未过继续门则保留 4h，满足停滞条件才开 B。 |
| 12h | 同规模比较 12h 与 8h，沿用同一增益及保护门，另对 4h 复核累计差。失败保留 8h。仅 8h、12h 完整终点能入围，禁止从滚动存档挑峰值。 |
| 独立确认 | 对最终拟部署组合和现役在新开发区各测一次，等权和 PD 同时非负且角色保护通过，再封权重与门禁。若失败，终止这轮晋级，不回头在该区选第二名。正式盲测使用全新清单，采用第一节双臂复核。 |

[纯策略盲测原始统计](runs/p6-4/promotion/pure/paired.json) 给出的配对差标准差，shared 等权 0.9489、PD 1.4964、PD 单地主 4.6862、PD 双农每人 2.1799、free 等权 1.9189。若量级相近，4,096 副名义 95% 半宽分别约 0.029/0.046/0.144/0.067/0.059。快测只能筛查明显退步。按 `(2.80σ/δ)^2`，检测 shared +0.015 和 free +0.035 约需 31,375 和 23,566 副。建议新盲测 **32,768 副**，两臂 2,555,904 桌。以实际入围版本的开发牌作成簇功效仿真，含 Holm 和重尾，开盲前锁定最终 n。盲测命令用 `--seed-file FILE --seed-sha256 SHA` 替掉 offset 和 num-seeds，验证也传相同两项。与 P6-4 的改进幅度只有在同牌对照时才报告。若现役仍是 P5-3，以现役为发布对照，欲另报对 4h 的盲差需事先注册第三臂和额外预算。

## 三、C++ 确定性收尾接入 unified_v1

### 3.1 调用链和证明边界

[P6-3 的开关对照](P6-3-RESULTS.md) 对 P5-3 仅把 `(certified_close,recapture,landlord_chain)` 从 `(True,True,2)` 换成 `(False,False,0)`，张量相同。shared 8,192 副三家等权 +0.1516→+0.1634，增量 **+0.0118 [+0.0086,+0.0163]**，PD 双农每人 +0.0065 [+0.0039,+0.0095]。这个估计包括三种能力及其后续牌路。P6 已从 P5-3 蒸馏，不能把这笔收益直接写进预期。

`ddz/nn/calibrated.py::CalibratedTeam.restore/adjust` 在 P5 专项重排后调用 `ddz/nn/plans.py::protect_closing`，如有 bomb_pair 再用 solved 阻止二次改写。`certified_close` 是 Python 总开关。`protect_closing` 将四个张量转连续 CPU 数组，依次经 `ddz/nn/closing.py`、`rocket_timing.py`、`rocket_follow.py`、`rocket.py` 各自的 `closing_moves` 分派。模式 0/1/2 最终原样下到 `cpp/search_bindings.cc` 绑定的 `ddz._ddz_search_cpp.closing_moves`。模式 3–6 是 Python 扩展。**证书生成不需要 P5 的 auction、pair、landlord_pair、pressure、bomb_pair、历史编码、belief 或任何私牌。** `plans.py::plan_hands/encode_plan` 是另一条特征路径，也不需要。

| C++ 输入 | 语义和校验 |
|---|---|
| `cards:uint8[B,7,15]` | 平面 0 自己，1–3 相对各席已出，4 明底，6 未知联合牌。由地主明底减其已出、逐点截非负得到地主持有下界。平面 5 桌面动作在扩展里使用，基础证明直接接收当前合法动作。 |
| `public:uint8[B,109]` | 下标 3 为 PLAY，4:7 首叫，15:18 地主相对位置，23:26 三席余牌，26:29 各席非过牌次数，38 底牌已亮。校验规则、角色、己手和未知张数。不能把固定地主规则混进来。 |
| `legal.rec:uint8[A,19]`、`offsets:int64[B+1]` | 连续数组，每行非空，偏移从 0 到 A 严格递增。前 15 列张数，15–18 为 kind、main、run、n。动作必须来自当前同规则生成器。返回 `uint8[A]`。 |
| Python 的 `owner,scores` | owner 对齐 CSR，仅用于把证书按状态归组和在已证动作内按网络选优。原 `protect_closing` 用 `−1e4` 遮住有证行的未证动作，空证行保持原样，`return_solved=True` 返回行掩码。 |

[cpp/closing.cc](cpp/closing.cc) 做公开信息下的保守充分性证明。返回空集合表示没有取得证书，可能还有必胜招。所谓“必胜”要求当前状态正确、后续己方每次继续选择认证路线，不能对任意后续裸策略选择作保证。

| 能力 | 证明内容 | 范围与 P6 取舍 |
|---|---|---|
| `Closing::initialize`、`Opponent::top_bomb/may_cover` | 以联合未见牌、两家张数和地主明底下界构造逐点上界。检查更大同类主体、连长、炸弹与火箭。忽略部分翅膀需求会多估可压制集合，只会漏证。农民视角也把同伴当作潜在干扰者。 | 无概率、无跟牌意愿假设。默认任何可能的外炸都跳过。可用。 |
| `Closing::keeps_bombs/mark/can_finish`，基础 certified close | 保留完整四张和火箭。先查合法整手出完，再用同规则生成领出集合。非末手均要求两家必过，末手可一次合法出完。4 bit 点数编码和记忆化子集递归证明余牌可分解。 | 默认 `allow_lower_bombs=false, recapture=false, landlord_chain=0` 时排除外炸，保住自有翻倍和仍可能的春天，按当前结算可证个人上限。**本轮唯一开关实验采用此档**，没有根据牌力、倍率或剩余张数调参。 |
| `Closing::mark` 的 recapture | 无直接强制路线时允许一次争夺。排除两家能借机走完，预留不相交且严格压过所有可能回应的 stop，含对手能同点的检查。两家都过也能主动出 stop，余牌接回基础证明。 | 无外炸、无待保春天/反春，源码另限己手 ≤12。可证明夺回牌权。12 是覆盖范围限制，严格零手调首轮不带入。 |
| `LandlordChain::can_win/after/mark` | 地主找存在的己方应手，对联合未见牌与两家张数允许的所有对手回应验证，包括都过、单家接、下家接再被上家反压和反炸。每次扣牌，农民可能走完或预算不足即不能据此颁证。 | 仅地主、己手 ≤10、两农均未走完且合计 ≤16。递归须无待保春天，工作量 1,024。模式 1 补空，2 长牌优先并在外炸可能时增验争夺。可能有外炸时仅保证胜利和自有炸弹的收益下界，诱炸可能赚得更多。保留为单独候选，首轮不启用。 |

**必须拒绝的迁移**。不接入 `rocket.py::extend` 的筹码 ≥8 时 32 次、否则 12 次尝试和诱炸独占动作，不接 `rocket_follow.py::closing_moves` 的 18/14 张范围、`rocket_timing.py::can_wait/closing_moves` 中高倍让牌与报单分支、`closing.py::intervene` 的短手 ≤4、四张及外炸组合筛选。某些分支也带后续胜利证明，但挑时机或缩小候选集已经改变策略偏好。拒绝 P5 margin、农民 cover、PairNet、炸弹专项与额外 `--finish-guard` 叠加。`ddz/env/finish.py::best_finish` 仅证本手最高分，与多手证明不可混称。C++ 明确禁止 `allow_lower_bombs && recapture` 和非零 chain 配 `recapture=false`。不能删除预算上限强行全局递归，或把未完成的树当作已证。

### 3.2 最小接法

新增 `ddz/nn/certified.py`，直接使用现有 pybind，第一版不改 `cpp/closing.cc`、网络结构、P5 分派、导出 schema 或任何张量。建议接口如下。

```python
def certificate_mask(cards, public, rec, offsets, *, rule_id, mode) -> np.ndarray: ...
def choose_certified(scores, offsets, allowed, *, tie_order) -> tuple[np.ndarray, np.ndarray]: ...
def certified_root(view, legal, logits, *, mode) -> int | None: ...
```

1. `mode=off|forced_v1`，默认 off 完全旁路。仅 classic 的多选 PLAY 行进 C++，其它行散回全零。`forced_v1` 显式固定 `allow_lower_bombs=False, recapture=False, landlord_chain=0`。用 CPU 原始数组，一批一次调用。任何非法 CSR、非有限分数、掩码形状异常都记故障并使验收失败，运行期禁用该扩展回退至经验证的裸策略。不允许错规则或识别不确定时生成“必胜”提示。
2. `choose_certified` 返回局部动作索引和 solved 行。仅在 solved 的合法子集取原 FP32 分数最大值，同分按原始规范顺序。空证行逐项保持原决策。无需改写 logits 为负无穷，避免 `arena.greedy` 的有限性检查和有限哨兵越界问题。`ddz/nn/unified.py::RoleTrunk/UnifiedPlayHead.forward` 只负责角色调制、合法动作和余牌打分。别改 `ddz/nn/model.py::Model.logits`、`PolicyOnly._logits_from_h` 或 PPO 的 logp。
3. `ddz/cli/arena.py::_run` 增加 `--closing-mode`，仅给候选 A。`ddz/train/arena.py::play_batch/_choose/greedy` 以可选参数传入，已有 CPU `b` 和 `scores` 可直接做根选择。只触及 PID 0 PLAY，不能附着到所有同架构对手。记录 `A.closing_mode, closing_sha256, closing_adapter_sha256`，原只检测 `landlord_chain` 的逻辑会漏掉基础模式。两臂协议相同，仅白名单允许该处理差异。
4. `ddz/search/deadline.py::SearchPolicy.analyze` 在唯一招、原有合法性和根分数检查后、返回纯策略或构造候选前调用 `certified_root`。命中就返回 `SearchDecision(mode="certified_close", worlds_completed=0, switched_from_prior=False, ...)`，另外记录是否改变原 top-1。无命中原路径不变。仅修改先验分数仍可能被 `ddz/search/candidates.py::select_root_candidates` 和续打翻案，故根节点直接返回。`ddz/search/watchdog.py::_worker/TimedSearch` 透传模式，父端回退使用同一证书逻辑。`ddz/cli/advisor.py::_print_advice` 仅提示经核对的当手。首轮模拟续打内部保持原策略，GPU 档开关另需正式搜索验收。
5. 单测沿用 `tests/test_closing.py` 的 `333344` 先炸、已知明底排外炸、隐藏火箭、飞机、同点 stop、对方恰能走完、反春和全部隐牌分拆案例。新增 `tests/test_unified_closing.py`，验证批量/单桌一致、无证逐位一致、混合 CSR 不串行、无私有标签、平分、关闭透传、不改变权重与叫抢、不会进入火箭 Python 分支。利用 `ddz/cli/audit_closing.py::ceiling/finish/check` 对已得牌谱复核证明，扩展模式才用 `ddz/cli/audit_chain.py::explore`，后者展开的是实际发牌上的回应。

### 3.3 一次最小对照，严格限制范围

- 冻结同一个 `3e8e23d1…`，A=off，B=forced_v1。仅一次 **8,192 个不同开发种子**，shared、三家等权、FP32、无搜索。每臂 8,192×3×7=172,032 桌。优先用已验证的 `runs/p6-4/4h/eval/h4-*-shared` 作 A。若新入口改变协议哈希，必须双臂在同一实现重放同一批 8,192 副，或用冻结旧入口的等价对照适配器并独立验证。禁止静默放宽 `_protocol`。不增加 free、第二套牌、其它开关臂或搜索整局。
- 记录多选 PLAY 分母、证书覆盖率、实际改招率、首个差异前缀、地主/两农及 PD 双农、每副原分差、胜负反转、倍率和最大 1% 贡献。不能只看命中子集。证明审计或合法性失败立即废弃。
- 仅 **144 个固定局面** 用 `ddz/cli/bench_latency.py::latency` 同流计时，旧 off 延迟作历史参照，另在同局面记录 CPU 纯策略及证书耗时。不要调用 `main` 中额外的 GPU 吞吐循环。命中单列，未命中 rollout 要求满 128，枚举与采样单列。P99 ≤ 600 ms、最大 <3,000 ms、超时/回退/丢批均为 0，CPU 证书 P95 附加 ≤2 ms。上述为实验门，不能替代正式压测。
- **保留条件**为 shared 等权 Δ ≥+0.005 且配对下界 >0，PD 点差 ≥−0.005，PD 双农及各单地主无 CI 上界 <0，满足全部正确性和延迟门。跨零只存档，收益不正或破坏证明则关闭。合格仅允许纳入最终组合候选，不能据此给已发布快照静默增配。新权重上需在最终组合评测中重新验证。

## 四、搜索蒸馏蓝图

### 4.1 现有实现能复用什么

- `ddz/cli/distill_search.py::training_seeds/label/confirmed/fit/main` 已支持普通策略包，排除 `SPECIALIST_SCHEMAS`，故能加载统一网络。`ddz/cli/bench_search.py::policy_traces/positions` 以 FP32 贪心自博弈生成多个合法动作的 PLAY 状态，原 `label` 每副随机取一个非残局，若没有可选点直接抛错。新采样应记 `no_eligible` 并按预定顺序取下一副。原脚本独立加载学生、冻结主干，仅更新 `play_head.*`，目标为一半冻结全合法分布加一半搜索改招 one-hot，未确认行保持原分布。默认 256 例、Adam 2e−5、4 epochs，每 epoch 累积全部小批后只做一次更新。不能把“4 轮”误作每 64 行更新一次。
- `ddz/train/distill.py::search_target/search_labels/search_examples` 已能在三家真实外部 shared 桌按角色抽样，且检查世界数、弃批、时限、原招一致性。旧 `search_labels` 每家最多 512 根，`search_examples` 绑定旧 seed 区、教师摘要和格式。`ddz/cli/distill_unified.py::train` 每 8 个采集块仅在首轮首批加入一次该辅助。保留旧流程，增加版本化读写器。`ddz/cli/search_labels.py` 面向地主高倍专项和 `landlord4`，不作 P6 通用教师。
- `ddz/search/candidates.py::select_root_candidates` 保留策略 top-1、本手可走完、可过、最高先验裸炸和火箭，再补候选。宽 12 是常规目标，强制召回可能超过 12。`ddz/search/deadline.py::_select_by_paired_diff` 在同一组世界上用 `J=平均原分差−0.5×SE` 取正值最佳。它没有 MCTS 访问次数。借鉴 AlphaZero 的是冻结策略→搜索改进→重新拟合→整局挑战闭环，绝不伪造 visits 或把 J 当概率。
- `ddz/cli/bench_focus.py::paired_gaps` 用新的随机流 `[93,seed]`，每批抽 256 个共同世界，仅比较原招与提案，返回每世界 `score[:,1]−score[:,0]`。默认 2 批，旧蒸馏显式用 1 批。续打都来自给定网络，不会因为前缀来自 PD 就自动模拟 PD。所得是信念模型下的估计，仍需外部对局检验。

### 4.2 哪些状态值得花算力

[旧搜索标签](runs/p6-1/labels/search.jsonl) 来自 P5-3 教师。288 副里有 287 个根、97 个送独立复核、56 个通过 `mean>SE`。逐行重算 `mean>2×SE` 仅 34 个，占全部 11.85% 或复核的 35.05%。地主、下家、上家通过更严门分别 11/96、10/95、13/96，PD 前缀 11/95。下表只用已有记录，不重放对局。

| 历史根的 `len(prefix)` | 根 / 复核 / >1SE / >2SE | 根平均 ms | >2SE 占全部 |
|---|---:|---:|---:|
| ≤12 | 80 / 28 / 11 / 5 | 1,222 | 6.25% |
| 13–30 | 160 / 56 / 37 / 22 | 873 | 13.75% |
| >30 | 47 / 13 / 8 / 7 | 556 | 14.89% |

前缀含叫抢、加倍和过牌，仅为阶段代理。新计划按公开总余牌 `R=sum(public[23:26])` 分箱。从 [4h/latency/latency.jsonl](runs/p6-4/4h/latency/latency.jsonl) 的 136 个 rollout 重算，R≥40 的 55 个平均 371.6 ms，25–39 的 69 个平均 248.8 ms，≤24 的 12 个平均 172.9 ms。未测各箱 P6 改招正确率。另据 [P2-5-FOCUS.md](P2-5-FOCUS.md)，历史专项首攻 34 次改招仅 20 次独立模拟增分，农民配合 16 次有 15 次模拟增分，实际牌仅两副增分。旧模型和小样本都只能用于定试采比例。

**首选中盘，重点双农与陌生搭档，同时给 PD 单地主留量。** 开局成本最高且候选截断风险大，保留覆盖。后段排除 `should_use_endgame` 与确定性证书可解行，避免把有限隐牌样本当成可证明答案。每副最多一根，在看结果、教师偏好和牌局终分之前固定分层、随机选位，不能按胜负或倍率补样。

- 阶段配额为开局 20%、中盘 60%、非求解后段 20%。阵容另设边际配额，本方双农 40%、本方单地主 30%、混合桌的本方单农 30%，农民上/下家各半。前缀 PD/ADP/WP 为 50/25/25，首批统一叫抢。固定轮换目标桶，候选不足记缺口和有效样本数，绝不使用对手手牌或真实隐藏分配补齐。双农是阵容维度，不能和开局、中盘三者相加。
- 每桶报 `eligible, roots, complete, proposed, checked, accepted, positive_recheck, seconds, accepted/hour` 和学生相对原策略的配对原分。一次性试采后以每 GPU 小时通过复核数和独立复查原分决定下一版配额，冻结后不得用盲牌调分布。

### 4.3 采集、去噪和训练的实现合同

1. **冻结教师**。从合格裸策略复制到新实验目录，保存权重、规则、编码、候选器、belief、根/续打精度、配置、二进制、抽样算法和种子登记摘要。新增 `ddz/cli/distill_search.py::collect_roots/label_v2`，复用 `arena.play_batch` 与 `bench_search.positions`。只给教师 `PolicyView+legal`。seed/prefix 仅供隔离重放和抽样，决策流另由不依赖发牌值的 `root_stream` 产生。
2. **单桌基准和四桌试验分开**。`runs/external-18def9e/search_probe.py::Probe.submit/advance/process` 以一个调度线程合并多桌同一步续打。移植至拟新增 `ddz/search/batched_teacher.py::BatchedTeacher`，每桌独立 `BatchedRollout`、世界流、step_seeds、截止时钟、轨迹和缓存地址 `slot×stride+traj_id`。按实际世界数×实际候选数上界预留 stride，含复核的 256×2，不能只取 64×12。完成后清槽，丢弃不完整批，禁止跨根复用随机状态。沿用 `run_rollout_batch` 的状态和动作分块、增量 GRU、逐轨迹采样。保留单桌路径作为一致性基准。
3. **精度必须贯通**。按 [REPRODUCE.md 的 FP32Rollout](runs/external-18def9e/REPRODUCE.md) 保持原生根精度，只将续打置为 FP32、矩阵精度 highest。`ddz/search/rollout.py::run_rollout_batch` 会自行决定 BF16，仅改 `SearchPolicy.use_bf16` 无法管住独立复核。新增 `rollout_precision="auto"|"fp32"`，贯穿 `_score_worlds`、合批和 `paired_gaps`，禁在并发代码中翻转共享布尔量。为复核另加 `check_stream`，沿用旧调用默认值。重复调用同 seed 的 `batches=1` 会得到相同抽样。新教师与线上原生档独立命名。
4. **接受标准**。只收 `mode=rollout`、128/128 世界、无弃批、无回退、合法、无重复、耗时 <3,000 ms 的根。要求候选 0 与冻结 FP32 原招相同，`switched_from_prior=true` 且确实换招。对选定的两个动作用独立流重抽 256 个共同世界（不能复用选招时的样本数组，允许随机重合的分牌）。检查数值有限，定义 `g_i=新−旧`，`SE=std(g,ddof=1)/16`。全量 `mean(g)>2×SE`，前后 128 均值都正，去掉最大正贡献一项后总和仍正。若 SE 为零，仅允许全样本严格正且无非法样本。全零拒绝。该阈值是工程筛选，不能推导超越现役的置信度。固定随机抽取通过项的 10% 另用 512 个新世界审计方向，审计仅统计，不反复抽到通过。每个候选最优值都经过选择，禁止拿初筛 J 自证。
5. **可追溯数据**。按 `ddz_search_improvement_v2` 写独立分片。行含 `root_id, split, teacher_sha256, opponent, lineup, role, R, seed, prefix, seat, public_digest, legal_digest, prior, choice, action_raw, profile_hash, precision, streams, mode, worlds, elapsed_ms, discarded, gap_mean, gap_se, halves, accepted, reject_reason`。分片清单附哈希、起止编号、各桶分母与被拒绝原因。重放重建合法表、规范键和 FP32 原招。拒绝受损、跨版本、重复、越界或未登记样本。用独立 split 做留出，按整副牌隔离，不把同一局前缀拆到训练和验证。只把公开编码送入网络，禁止携带实际隐牌、私有 critic、事后输赢和 seed 特征。
6. **首个学生**。新增 `fit_v2`，从另一份核过 SHA 的普通策略加载，固定历史、主干、bid、belief，更新 `UnifiedPlayHead` 的 `query/candidate`。每个确认样本配 3 个同桶未改招或未确认的原分布样本，先去重，不足时从独立训练根补。目标 `q=(1−λ)π₀+λ·one_hot(choice)`，确认 λ=0.50，保留行 λ=0。以完整合法 CSR 的 `−Σq log πθ` 对状态求均值，不能只在搜索 top-12 归一化。使用 Adam、2e−5、4 个全量累积步、微批 64、全局梯度裁剪 1.0，按总行数加权。原 `fit` 将所有编码缓存到设备，新版分片在 CPU 缓存并按批搬运，控制显存。验证 `save_policy_only` 后只有 `play_head.*` 有变化，训练代数继承父本，另记蒸馏步和父哈希。没有正例不得导出。
7. **后续迭代**。若离线过门，冻结学生作为下一轮教师并用新牌重新采样，不混用旧提案。在线形式只考虑交替冻结一段训练→离线标注→独立辅助更新。不能在 PPO 的行为轨迹中把原 `picks/old_logp/targets` 替换成搜索动作。策略导出包缺少训练头，后续 PPO 必须从匹配的完整父断点分叉、显式导入学生出牌头并处理其 AdamW 动量与 critic 校准，不能声称精确断点续训。
8. **测试**。在 `tests/test_distill_unified.py` 和新增 `tests/test_distill_search_v2.py` 覆盖 0 方差、单个极端值、两半冲突、精度导致假改招、流碰撞、合法动作重排、空根、无正例、标签归一、只有出牌头更新。用 `tests/test_paired_search.py` 的分组思路验证缓存隔离、座位与重放一致，用 `tests/test_privacy.py` 验证只有公开输入。

### 4.4 RTX 5080 算力账本

**实测边界**。4h 的 144 局面为 3.625 次/s，含便宜的残局，直接乘 3,600 约 13,050 次/h。仅 136 个 rollout 平均 291.76 ms，约 **12,339 根/h**，还未扣除选位、复核和拒收。按 0.35 s 保守估算只有 10,286 根/h。50,616 行/s 是 GPU 常驻批量 actor 前向，不能作搜索标签吞吐。

[四桌原型报告](runs/external-18def9e/REPORT.md) 使用的是 **P5-3**。只改续打 FP32 时 1 桌 1.28 次/s，4 桌 3.11 次/s、2.43 倍、P99 2.309 s、最慢 2.416 s，144 根相对同精度单桌的动作、世界数和候选摘要差异都为 0。8 桌 5.02 次/s，已有 6 次世界数、1 次动作不同。原生 BF16 的 4 桌 2.90 次/s，8 次动作不同。FP32 单桌自身与 BF16 军师也有 8 次不同。不能用 4 倍并发、2.43 倍和 2.5 倍重复相乘。P6 四桌换算只作容量情景，固定请求延迟与整批墙钟吞吐分别测。

**核价公式**。令 r 为单独搜索时每秒处理的根数，u 为扣掉生成前缀、解码、I/O、队列和复查抽检后的有效时间比例，v 为完整且原招一致的比例，s 为其中改招比例，c 为一次 256×2 独立复核相对单根搜索的平均时间，a 为复核后通过去噪的比例。所有分母包含被拒行。若根和复核批量效率不同，分别计时，取 `c=t_check/t_root`。

```text
根尝试/h = 3600 × r × u / (1 + v × s × c)
独立复核/h = 根尝试/h × v × s
可用改招/h = 独立复核/h × a
```

基准假设 `u=0.85,v=0.95,s=0.24,c=0.60,a=0.40`。s 借用 [pilot/timing.json](runs/p6-4/promotion/pilot/timing.json) 的 86/360≈23.9%，其分母含残局，不等于新标签池的实测改招率。c 受候选数、共同世界和续打长度影响，不能只按 `512/(128×12)` 定价。a 取 40% 略高于旧标签只过 2SE 的 35%，再加分半和极端值检查后可能更低。预算应同时看保守行。

| 情景 | r，每秒 | 根尝试/h | 独立复核/h | 合格改招/h |
|---|---:|---:|---:|---:|
| 单桌按 0.35 s | 2.86 | 7,691 | 1,753 | 701 |
| 单桌按 4h 非残局均值 | 3.43 | 9,226 | 2,103 | 841 |
| 四桌假设复现 2.43×，从 0.35 s 起算 | 6.94 | 18,689 | 4,261 | 1,704 |
| 单桌保守，c=1.20、a=0.25 | 2.86 | 6,865 | 1,565 | 391 |
| 四桌保守，仍假设 2.43×，c=1.20、a=0.25 | 6.94 | 16,681 | 3,803 | 951 |

以上为过滤后的候选正标签，未证明真实净分增益。每小时若另留 10% 正例作验证，基准单桌约 631 条训练正例、四桌约 1,534 条。目标 4,096 训练正例另配独立验证，约需 6.49 / 2.67 GPU 小时，保守时约 11.64 / 4.79 小时。用试采实际输出覆盖表中假设，四桌一致性失败就按合格单桌重算，不降低筛选标准。

**在线成本**。旧续段每小时 5,474/3≈1,825 代，新轮换预计约 1,600 代、4,451 万训练行/h。即使每代只插一个 0.35 s 的根，单卡串行额外耗时含复核约 `1600×0.35×(1+0.95×0.24×0.60)=637 s`，每小时原计划多花 17.7% 时间，只产约 146 个正标签。每代 8 个约再加 5,093 s。这里尚未加前缀和抽检开销。全表在线即使只取训练行的万分之一，也要约 4,451 根。四桌合批需要足够待处理根，不能直接套给阻塞式每代一个根。优先离线，明确隔离 GPU 时段。未来若改交替在线，先按每 4 代最多一根、每 120 代固定教师版号做短试，额外墙钟 >5% 或 PPO 行吞吐降幅 >5% 即停。

### 4.5 试采和学生晋级门

| 阶段 | 停止条件与输出 |
|---|---|
| 数值试采，最多 0.5 GPU h | 先同流 144 根单桌对四桌，再取新训练分区 1,024 个非残局根，比较同精度动作、模式、世界数、候选分数摘要和超时。要求零差异、零非法、零弃批，并在同一批负载下吞吐 ≥1.5 倍，才启用四桌。与原生 BF16 的差异另报。若不通过则保留较快且一致的单桌基准，不采用八桌。 |
| 质量试采，最多 1 GPU h | 每条都走完整过滤。至少 1,024 个根、100 个正例、完整率 ≥95%，独立复查至少 50 条，不足时扩大抽检比例且记入耗时。复查方向仍正 ≥75%，合格改招 ≥500/h 才准量产。否则终止本轮。 |
| 离线生产，最多 5 GPU h | 使用专属 train 和 validation 区，目标 4,096/至少 456 个正例，分母独立，试采不混入。按分层最低完成率 80% 校验。保守四桌约 4.79 h。若按实测速率无法达到，停止扩产。仅在训练正例 ≥2,048、独立验证 ≥256 且覆盖合格时允许小规模探索，明确标小样本，不降晋级门。 |
| 学生拟合与验证，最多 0.25 GPU h 加开发复赛 | 留出确认招的平均对数概率相对教师提高，未确认行的 `KL(π₀‖π学生)≤0.010`，bid/历史/主干/隐牌张量不变。任一失败不进整局。先 4,096 shared，等权和 PD 均不负再补至 8,192，free 4,096。相对冻结教师要求等权 Δ ≥ +0.005 且下界 >0，PD Δ ≥0、free Δ ≥−0.015，满足第二节角色和漂移保护。一次不通过即保留原教师，不追加多轮追分。 |

## 五、施工排程、预算和最终签收

所有机时均为**本轮后台作业释放设备以后的新增量**。训练、对局、测速、标注按阶段串行，绝不搭车占用正在验收的卡。预算按一张 5080 独占时段估算，CPU 对局、回放与签收另排。未实测新增方案的吞吐，按每阶段台账校正。到上限先停，禁止边跑边放松门槛。

**成本依据**。`runs/p6-4/4h/eval/h4-*/summary.json` 的 `match_seconds` 显示，8,192 副 shared 一臂 PD/ADP/WP 分别为 609.53/34.35/33.60 s，4,096 副 free 为 284.98/16.30/16.10 s。前者约 11.3 分钟墙钟，其中 GPU 对局约 68 s。两协议合计约 16.6 分钟、GPU 约 100 s，未含启动和回放。4,096 副 shared 快测约 5.6 分钟/臂。144 次搜索按 3.625 次/s 约 40 s。下表给回读、审计和吞吐波动留了余量。

| 顺序 | 预算，GPU 小时 | 去留决策 |
|---|---:|---|
| 0 现有 P6-4 验收和 v2 | 原作业不重复计费。CPU 复核不占 GPU。若 GPU 正式档缺整套 10,000 个请求，按 0.35 s 另预留约 1.0–1.3 h/套 | 先完成 scope 和原验收，再核门禁、PD 风险和发布档位。不满足则维持现役 |
| 1 证书开关 | 0.05–0.10 h，另留 CPU 约 10–25 分钟及回放 | 限第三节的一次最小对照，过门仅保留开关候选 |
| 2 A 线至 8h | PPO 4.0 h，暂停快测、完整复赛和漂移审计预留 0.25 h | 6h 止损，8h 决定结束或延长 |
| 3 至 12h，条件分支 | 再 4.0+0.25 h | 10h 止损，12h 与 8h 同门比较。只在 A 停滞时用 B 的 2.0+0.15 h 代替直接延长，B 通过再预算 2.0+0.15 h 至 8h |
| 4 搜索蒸馏 | 0.5+1+5+0.25 h，另留 0.15 h 开发复赛，封顶 6.90 h | 先核数值一致与标签复查，再按净分淘汰。无正收益不进在线 |
| 5 最终组合独立确认与新纯策略盲测 | 开发确认预留 0.15 h。32,768 副双臂按历史比例约 0.43 h GPU，串行约 2.78 h 墙钟，另留校验时间 | 主候选只送一次。含收尾时验证实际组合，裸策略目标单独列。若组合未通过则不切换，不能在同批盲牌上逐个尝试备选 |
| 6 下一版 3 秒复验 | 若沿用 5,940 桌规模，历史 pilot 757.69 桌/h 对应约 7.84 h，先预留 8–10 h，依冻结对手和实际吞吐重估 | 新牌、新协议、既定门禁。该规模仍属搜索回归，不能宣称搜索增益。正式因果对照另立预算 |

**最低代价决策点**在第 1、2 步后，新增约 4.30–4.35 GPU 小时即可同时判断无阈值收尾和 8h 续训。走满 A 线至 12h 加完整蒸馏上限约 15.50 GPU 小时，不含发布压测、最终确认与新盲测。第 6 步与 10,000 副完整搜索因果对照分账。历史 [PD 六桌请求计数](runs/external-18def9e/REPORT.md) 约 63.64 次/副，按 0.35 s 估计，仅一名对手、一个协议、10,000 副的搜索臂就需约 61.9 h，不能承诺用一夜证明普遍搜索增益。

### 签收文件与退出条件

- [ ] **发布负责人**保留 v1 原件，封存 pure、scope、search、latency 与冻结代码，出具 v2 dry-run 和风险结论，分别验 CPU、GPU 和视觉。模拟权重损坏后可退回 `e2d14a336250…`。无证据、不合法或无法回滚均不切 active。
- [ ] **训练负责人**在新的 `runs/p6-5/` 子目录交付父子计划、里程碑断点/策略及哈希、实际阵容、日志、两类漂移、门禁结论和整副配对报告。主结果按预定终点披露，保留失败分支，不动 4h 原件。
- [ ] **评测负责人**单列裸策略、证书增量、蒸馏增量和最终组合。标明使用过的开发牌、独立盲牌、搜索复验范围和角色退步。禁止把吞吐、教师认可、胜率或模型间接对比当作同权重搜与不搜的直接收益。
- [ ] **停止原则**为任一阶段硬门失败即停止该分支，留下最近已验证的独立快照。没有通过完整发布门的实验，不改变用户默认军师。
