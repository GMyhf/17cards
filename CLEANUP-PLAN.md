# 17cards 清仓与兼容性审计

**验收期间维持 P5-3，暂停清仓。** 等搜索停写、证据封存后，第一批可归档 4 个独立入口。P6 正式替换并通过回退演练后，第二批可再归档 14 个历史入口。两批都不删除模型实现、搜索实现、YAML、原生代码、测试或发布权重。可释放的主要磁盘空间在旧训练恢复档，另设离线备份门槛。

| 查阅顺序 | 用途 |
|---|---|
| 第 1.1–1.2 节 | 先确认摘要锁、加载路径和跨代依赖 |
| 第 1.3–1.6 节 | 按文件查直接入度、文档出处、归档边界和重复代码 |
| 第 2 节 | 根文档逐份迁移、断链与反向链接 |
| 第 3 节 | 全部测试的归属、成本及快速回归命令 |
| 第 4 节 | 本机资产的容量、永久保留项与有条件回收量 |
| 第 5 节 | 未来维护窗口的两批命令、验证及撤销 |

**基线**为 `main@273466ef56ef06442ee7109abd1d2e5a80bdcef52a412c09a14bbf61a75402b1` 加工作树。开始时已有 8 个修改项（`ddz/cli/{distill_unified,train_unified}.py`、`ddz/nn/{model,unified}.py`、`ddz/train/{distill,learner}.py`、`tests/test_{distill_unified,unified}.py`）与 5 个未跟踪项（`P6-3-RESULTS.md`、`P6-5-PLAN.md`、`ddz/cli/paired_search.py`、`ddz/nn/partner.py`、`tests/test_paired_search.py`）。仅保存 HEAD 会遗漏当前候选所需代码。本文按工作树内容推断，不对验收结果作判断。

**取证边界**　单进程低优先级解析源文本、构建文件、脚本、配置、文档、已有清单和文件元数据。只对小文件核对摘要。两份本地扩展与 pure 记录一致，4h 计划里 code、training_code 所列的 train_unified、partner、unified、learner 也与工作树逐项相符。权重只检查 ZIP 内小型 `data.pkl` 的 pickle 指令和标量，未反序列化对象、读取张量、导入项目、执行 CLI、运行 pytest、编译、启动推理、对局或 GPU。`promotion/search` 只查静态协议的代码清单及协议/范围文件存在性，未取比赛结果或统计其体积。所有执行片段均为后续计划。8 个 Bash 片段已通过语法检查，内嵌 Python 已通过 AST 解析，均未执行功能验证。

**读表速查**

从军师查起，依次检索 `advisor.py`、`recommended.py`、`calibrated.py` 和两处 `arena.py`。从训练查起，依次检索 `train_unified.py`、`distill.py` 和 `learner.py`。只需核准删除范围时直接看第 1.5 节与第 5 节。

## 1. 文件全量依赖图谱与四级分类

### 1.1 必须先处理的硬依赖

1. **晋级有文件级摘要锁**。`runs/p6-4/promotion/analysis.py:113–117,193–200,241–245` 和 `ddz/cli/paired_search.py:208–219` 均按原路径验摘要。实际检查 `pure/protocol.json` 的 5 项、`pilot/protocol.json` 和 `search/protocol.json` 各 49 项，源码/配置当前均匹配。后两份包含纯策略的 `cli/arena.py`、`train/arena.py`、`eval/{douzero,perfect,public}.py`，另加 `cli/{paired_search,check_opponents}.py`、`configs/adaptive3.yaml`、**整个 ddz/nn 的 29 个 Python 文件和 ddz/search 的 12 个 Python 文件**。只改注释也会改变摘要。协议外仍有运行依赖。保留完整工作树快照、两份扩展和原始协议后，旧证据在原快照上复核。
2. **入口与授权发布不同**。`advisor_cv.bat:2 → advisor.bat:14 → tools/best.sh:17–18 → ddz.cli.advisor`，普通手录从第二项起步。默认 `recommended / classic_rob_v1 / large_v1 / none / cpu`，可传 `--search-profile adaptive3`。`advisor.py:57–104,360–417` 的直接 Python 路径默认旧文件、standard3、auto，缺文件可产生随机网络，显式普通策略走 `weights_only=False` 与 `strict=False`。不能用命令退出码证明加载正确。`recommended.py:58–85,111–159` 硬依赖 v1 清单、BASE、`actor.cover`，发布限制 v3、139533 代和主干不变。P6 的 PolicyOnly 没有 cover。上线需独立的版本化推荐机制和严格加载，禁止往 v1 清单塞 P6。
3. **实际现役与回退**。`runs/p5-2/release/active.json` 实测 SHA-256 为 `26f37e52c68b02ce8e337e26fd92b35d25dd9c95f27b845a8da73eb8785f683c`。顺序为 `e2d14a3362 → 1536d7808d → 1be5aa9ec5 → p5-139533`，最后还尝试本机不存在的 `runs/p5/pilot01/champion.pt`，仍须匹配 BASE。`p5-157241` 是训练对手，未列入推荐回退。两档都在 `train_unified.py:124–138,425–430` 加载，`--p53` 单独必传。该函数检查规则并记录身份，未把对手摘要传给 `expected_sha256`，所以清仓回归要主动钉住摘要。
4. **P6 的实际依赖**。`train_unified → train.distill → cli.{bench_focus.paired_gaps,bench_search.positions/replay,distill_search.confirmed}`，这些旧 CLI 是顶层导入。`distill_unified` 也走同一层。`check_advisor → cooperation_data.play → bench_landlord.public_rows / landlord_data.best / response_data.results`。`audit_chain → audit_closing.ceiling / bench_pressure.initial_stake`。`P6-5-PLAN.md:314,327–330` 还要复用这些审计和蒸馏能力。`x.perfect` 单独用 Python 3.7 按路径启动 worker。`paired_search` 直接取 `check_opponents.observation`、`TimedSearch`、`load_policy/replay` 和三家适配器。
5. **视觉链**。`advisor.run_advisor → cli.vision.run_vision → vision.{source,reader,table} → env.public_tracker`。`reader.py:67` 同目录读 `glyphs.png`，`source.py:56–64` 读 `capture.ps1` 并启动子进程，二者已列入 `pyproject.toml` 的 package-data。保留 OpenCV 可选依赖、两个 bat、best.sh、整包、模板生成器及本地 cv 原件。`--check-model` 在导入视觉前就返回，不能代替视觉验证。

### 1.2 按真实权重解析加载闭包

| 文件或身份 | 元数据及实际分支 | 依赖结论 |
|---|---|---|
| `p5-139533/policy_latest.pt`、`p5-157241/policy_latest.pt` | 代数各为 139533、157241，均为 `ddz_team_v1 / large_v1 / hand_after64`，farmer_cover=off | `train/arena.py:30–69` 读入内嵌 ArchConfig，构造 Model、导出，再由 `TeamPolicy.restore → LandlordPolicy.restore` 严格还原。两档都必须有 farmers 与 landlord |
| `release/e2d14a3362….pt` | `ddz_team_v3`，139533，bid_plans、pair_plans、landlord_plans、landlord_conditional、landlord_evidence、landlord_control 均真，cover=off，certified_close 与 recapture 为真，chain=2 | `CalibratedTeam → TeamPolicy → LandlordPolicy → PolicyOnly`。AuctionNet 与两侧 PairNet 依赖 plans，地主侧还用 evidence.Responses、holding.Holdings。未见开启 bid_strength、bomb_responses、bomb_guard、landlord_pressure 的标志 |
| `1536d7808d… / 1be5aa9ec5…` | 都为 v3、139533，有 bid_plans、pair_plans、收尾和夺回。前者还有条件地主头与证据/控制，均未写非零 chain | 同一恢复链。不要把 fallback 简化为普通 PolicyOnly。目录里另两份 v3 的 `02a28f812f… / ee9356ad67…` 不在 active 队列，仍属发布史 |
| `p5-4/transfer/policy_latest.pt` | v3、157241、chain=2 | 外测迁移对照。与同代 v1 是两个不同对象 |
| `p6-3/cold/unified_v1/policy.pt`、`p6-4/4h/rl/policy.pt` | `ddz_policy_v1.2 / unified_v1 / hand_after_unified_counts`，代数 1628、7471 | `nn/model.py` 在构造 counts 时需要 partner，`nn/export.py` 导出不含 partner 与 critic。`train/distill.py:269–297` 配对读取 critic 并校验策略摘要。YAML 初始档仍是 hand_after_unified_v1，不能据此重建 4h |

**容易误判的边**　`nn/plans.py:26–34 → closing.py:39 → rocket_timing.py:54 → rocket_follow.py:70 → rocket.py:103 → _ddz_search_cpp.closing_moves`。chain=2 经过全部转发层，未启用 3–6 的额外偏好。`advisor.closing_context` 还取 rocket.exposure。`train/__init__.py` 预加载 checkpoint、collector、league、learner，其中 `checkpoint → nn.joint` 与 `learner → nn.joint / train.landlord_focus` 均为顶层导入，`nn.joint → nn.landlord_focus / farmers / landlord`。`search/__init__.py → deadline.py:13–30` 顶层导入旧推断、风格、防守、收益模块，`rollout.py:13` 还取 styles.response_logits。因此 none 或 adaptive3 不读取 P4 辅助权重，也不能直接删这些 Python 文件。

下面按顶层导入加必经局部导入、包初始化和首手推理可能需要的路径展开。限定本地模块，含扩展，排除标准库、第三方、非默认参数分支与单独发布动作。此处 A/B/D 均可能是当前硬依赖。

- **两档 v1 由 t.arena 加载的公共集合（36）**　`__init__` `_ddz_cpp` `e.__init__` `e.env` `e.finish` `e.rules` `e.types` `n.__init__` `n.belief` `n.critic` `n.export` `n.farmers` `n.history` `n.history_cache` `n.joint` `n.landlord` `n.landlord_focus` `n.model` `n.policy` `o.__init__` `o.csr` `o.encoder` `o.schema` `t.__init__` `t.arena` `t.checkpoint` `t.collector` `t.curriculum` `t.faults` `t.landlord_focus` `t.league` `t.learner` `t.sampling` `x.__init__` `x.assets` `x.public`。
- **现役手录推荐和 v3 推理在此基础上增加（31，合计 67）**　`_ddz_search_cpp` `c.__init__` `c.advisor` `c.recommended` `e.public_tracker` `n.auction` `n.calibrated` `n.closing` `n.cooperation` `n.evidence` `n.holding` `n.matchup` `n.opponent` `n.plans` `n.response` `n.rocket` `n.rocket_follow` `n.rocket_timing` `s.__init__` `s.candidates` `s.deadline` `s.defense` `s.endgame` `s.landlord` `s.opponent` `s.payoff` `s.rollout` `s.sampler` `s.styles` `s.watchdog` `t.champion`。
- 视觉再加 `c.vision`、`v.__init__`、`v.reader`、`v.source`、`v.table` 及两份资源。发布验证还需 `c.arena.read_scores`。`n.bid_strength` 与 `n.bombs` 是条件导入，保留原因是验收锁与可选包兼容，并未算入上述现役集合。

### 1.3 Python 逐文件反向依赖表

**口径**　AST 读取 202 个 Python 文件（ddz 150、tests 48、tools 1、下列 runs 辅助脚本 3）。解析 import、from、别名、函数内与条件导入，`from ddz.train import arena` 归到实际子模块。去重后 1,232 条指向 ddz 文件或两个扩展的显式文件边。只算直接来源文件一次，不把传递调用、文档、命令、字符串、每个导入符号重复计入。`n.export:17` 仅类型引用另有第 69 行运行时导入，计后者。未把“没有外部使用者”当作已证明事实。

| 代号 | 精确含义 |
|---|---|
| c / n / t / s / x | `ddz/cli`、`ddz/nn`、`ddz/train`、`ddz/search`、`ddz/eval` |
| e / o / v / 无前缀 | `ddz/env`、`ddz/obs`、`ddz/vision`、`ddz`。如 `n.model` 即 `ddz/nn/model.py` |
| T / R | `T.rules` 即 `tests/test_rules.py`。`R.analysis` 是 `runs/p6-4/promotion/analysis.py`，`R.diagnose` 和 `R.search_probe` 在 `runs/external-18def9e/` |
| @行 / ° / 文 | 来源文件与首个顶层 import 行，只有嵌套引用时显示首个嵌套行并标 °。文号查第 2 节，表示原文中精确的文件路径或 `ddz.cli.模块`，含示例，非可执行入度 |
| I / E | I 是上面的 Python 直接入度，E 是额外的脚本、子进程调用来源数，列在调用方末尾。包 `__init__` 的显式入度为 0 时仍由任一子模块首次加载自动执行。`python -m` 人工入口不虚增入度 |

以下 **184 项**专指 150 个 ddz Python、17 个工具和 17 个配置。cpp、根入口、视觉资源和测试另表列出。每项给一个主要类别。若 D 参与现役路径，保护强度与 A/B 相同。下表可按文件名全文检索，P5 依赖以第 1.2 节的闭包为准。

| 类 | 数量 | 执行语义 |
|---|---:|---|
| A | 91 | P6、工程底座或仍在使用的通用入口，必须保留 |
| B | 18 | 现役和旧包兼容，含由包初始化和打包测试带入的依赖。上位后仍保留 v1/v3 和回退能力 |
| C | 18 | 第一批 C1 共 4，第二批 C2 共 14。只退役独立旧入口，保留可复现归档；仓库外调用须另核 |
| D | 57 | 合并、隔离或提取公共函数的候选，现状禁止裸删 |

| 目录 | A | B | C1 | C2 | D | 合计 |
|---|---|---|---|---|---|---|
| `configs/` | 10 | 0 | 0 | 0 | 7 | 17 |
| `ddz/`（仅本层） | 2 | 0 | 0 | 0 | 0 | 2 |
| `ddz/cli/` | 27 | 2 | 1 | 5 | 33 | 68 |
| `ddz/env/` | 7 | 0 | 0 | 0 | 0 | 7 |
| `ddz/eval/` | 6 | 0 | 0 | 0 | 0 | 6 |
| `ddz/nn/` | 10 | 14 | 0 | 0 | 5 | 29 |
| `ddz/obs/` | 4 | 0 | 0 | 0 | 0 | 4 |
| `ddz/search/` | 8 | 0 | 0 | 0 | 4 | 12 |
| `ddz/train/` | 11 | 2 | 0 | 0 | 5 | 18 |
| `ddz/vision/` | 4 | 0 | 0 | 0 | 0 | 4 |
| `tools/` | 2 | 0 | 3 | 9 | 3 | 17 |

#### `ddz/nn/`（29）

| 文件 | 类 | I/E | 直接来源（末尾 ↳ 表示进程调用） | 职责、保留或收敛理由 | 文档 |
|---|---|---|---|---|---|
| `__init__.py` | A | 0/0 | — | 导出 Model、PolicyOnly、历史层。 | — |
| `auction.py` | B | 11/0 | `c.auction_data@17` `c.bench_auction@22` `c.combine_team@14` `c.fit_auction@15` `c.review_auction@15` `n.calibrated@6` `t.auction@7` `T.auction_pairs@8` `T.bid_strength@9` `T.recommended@13` `T.trick_control@21` | AuctionNet，bid_plans 为真，调用计划特征。 | — |
| `belief.py` | A | 1/0 | `n.model@12` | BeliefHead 参与导出及搜索。 | — |
| `bid_strength.py` | D | 2/0 | `n.auction@42°` `T.bid_strength@10` | AuctionNet 的可选 strength 分支，已锁摘要。 | — |
| `bombs.py` | D | 3/0 | `c.bomb_policy@16` `n.calibrated@36°` `T.bomb_responses@15` | 可选 bomb_responses/guard，CLI 与 v3 恢复仍引用，已锁。 | — |
| `calibrated.py` | B | 3/0 | `c.combine_team@15` `t.arena@52°` `T.auction_pairs@57°` | v3 restore / adjust，负责配合、收尾与叫抢。 | 文29@280 |
| `closing.py` | B | 11/0 | `c.advisor@178°` `c.arena@198°` `c.audit_chain@17` `c.bench_pressure@169°` `c.cooperation_data@231°` `c.recommended@149°` `c.screen_rocket@25` `n.plans@30°` `T.bomb_responses@14` `T.closing@19` `T.recommended@106°` | 收尾模式路由，也是 advisor 解释依赖。 | 文23@31 文28@67 文29@280 |
| `cooperation.py` | B | 17/0 | `c.audit_cooperation@17` `c.bench_cooperation@19` `c.combine_team@16` `c.cooperation_data@20` `c.fit_cooperation@16` `c.inspect_pairs@13` `c.review_cooperation@16` `n.bombs@6` `n.calibrated@7` `t.preference@7` `T.bomb_responses@16` `T.cooperation@9` `T.evidence@8` `T.holding@11` `T.recommended@14` `T.trick_control@22` `T.wide_pairs@11` | PairNet、候选与重排，v3 两侧使用。 | — |
| `critic.py` | A | 1/0 | `n.model@13` | Model 构造即需。训练价值头不随策略导出。 | — |
| `evidence.py` | B | 6/0 | `c.audit_cooperation@18` `c.cooperation_data@21` `c.fit_cooperation@43°` `n.bombs@7` `n.cooperation@68°` `T.evidence@9` | 地主响应证据 Responses 与近期出牌。 | — |
| `export.py` | A | 18/0 | `bots@12` `c.advisor@13` `c.distill_search@12` `c.train@20` `c.tune_bids@10` `n.__init__@2` `n.history_cache@7` `n.landlord@8` `n.model@14` `s.deadline@16` `s.rollout@10` `t.checkpoint@12` `t.collector@15` `t.eval_fast@11` `t.league@15` `t.learner@15` `t.sampling@10` `T.unified@16` | PolicyOnly 及旧 schema 常量，跨代共用。 | 文29@36 |
| `farmers.py` | B | 33/0 | `c.audit_cooperation@19` `c.audit_farmers@12` `c.bench_cooperation@20` `c.bench_farmers@16` `c.combine_team@17` `c.cooperation_data@22` `c.fit_preference@18` `c.inspect_pairs@14` `c.landlord_data@16` `c.review_cooperation@17` `c.train_landlord@15` `n.bombs@8` `n.calibrated@8` `n.cooperation@8` `n.joint@11` `n.landlord_focus@7` `t.arena@58°` `t.champion@16` `t.cooperation@8` `t.preference@8` `T.auction_pairs@9` `T.bid_strength@11` `T.bomb_responses@17` `T.closing@16` `T.cooperation@10` `T.evidence@10` `T.farmers@17` `T.holding@12` `T.joint@9` `T.payoff@17` `T.recommended@15` `T.trick_control@23` `T.wide_pairs@12` | TeamPolicy 和 FarmerHead，v1 与 v3 共用。 | 文9@71 |
| `history.py` | A | 6/0 | `n.__init__@3` `n.history_cache@8` `n.model@15` `T.history_replay@8` `T.sampling_p1@11` `T.training@145°` | 增量 GRU 与历史编码。 | 文2@81 |
| `history_cache.py` | A | 3/0 | `R.search_probe@19` `s.rollout@11` `t.sampling@11` | 搜索续打及采样缓存。 | — |
| `holding.py` | B | 3/0 | `c.inspect_pairs@15` `n.cooperation@193°` `T.holding@13` | landlord_conditional 构造 Holdings。 | — |
| `joint.py` | B | 8/0 | `c.train@24` `t.arena@46°` `t.champion@17` `t.checkpoint@13` `t.learner@17` `T.joint@10` `T.landlord_focus@5` `T.selfplay@8` | checkpoint 和 learner 顶层依赖，另支持联合包。 | 文19@64 |
| `landlord.py` | B | 15/0 | `c.audit_cooperation@20` `c.bench_cooperation@21` `c.cooperation_data@23` `c.review_cooperation@18` `c.train_landlord@16` `n.calibrated@9` `n.cooperation@9` `n.farmers@8` `n.joint@12` `t.arena@43°` `t.cooperation@9` `T.cooperation@154°` `T.farmers@18` `T.landlord@15` `T.wide_pairs@13` | LandlordPolicy 是 TeamPolicy 的父类。 | 文10@82 |
| `landlord_focus.py` | B | 5/0 | `n.joint@14` `n.response@10` `t.arena@55°` `t.champion@18` `T.landlord_focus@6` | joint、champion 与 response 顶层引入，亦支持 v2。 | 文12@12 |
| `matchup.py` | D | 6/0 | `c.audit_payoff@13` `c.fit_matchup@13` `c.response_data@74°` `s.deadline@17` `s.payoff@8` `T.matchup@15` | landlord8 加载器，deadline 直接导入。 | 文18@33 |
| `model.py` | A | 55/0 | `bots@13` `c.advisor@14` `c.bench_latency@16` `c.benchmark@13` `c.check_curriculum@18` `c.check_signal@17` `c.train@23` `n.__init__@1` `n.export@69°` `n.joint@13` `t.arena@17` `t.champion@15` `t.distill@24` `t.learner@16` `T.arena@15` `T.auction_pairs@10` `T.bid_strength@12` `T.bomb_responses@18` `T.champion@8` `T.closing@17` `T.cooperation@11` `T.csr@6` `T.curriculum@12` `T.deadline@10` `T.defense@15` `T.distill_unified@6` `T.evidence@11` `T.farmers@19` `T.finishes@14` `T.hand_after@10` `T.holding@14` `T.joint@11` `T.landlord@16` `T.landlord_focus@7` `T.landlord_paths@12` `T.long_league@10` `T.matchup@16` `T.opponent@11` `T.payoff@18` `T.policy_refinement@12` `T.privacy@9` `T.recommended@16` `T.resume@11` `T.returns@9` `T.sampling_p1@12` `T.search@13` `T.search_focus@10` `T.search_p2@13` `T.selfplay@9` `T.signal@9` `T.styles@14` `T.training@7` `T.trick_control@24` `T.unified@17` `T.wide_pairs@14` | ArchConfig、公共 Model 和 counts 分流。 | 文29@311 |
| `opponent.py` | D | 4/0 | `c.fit_opponent@9` `s.opponent@9` `T.opponent@12` `T.styles@15` | 持牌模型，被 s.opponent 顶层导入。 | 文14@10 |
| `partner.py` | A | 5/0 | `c.distill_unified@109°` `c.train_unified@257°` `n.model@107°` `t.distill@25` `t.learner@521°` | 训练标签与 PartnerHead，counts 模型构造也需要。 未跟踪。 | 文28@74 文29@199 |
| `plans.py` | B | 7/0 | `c.bench_cooperation@68°` `c.fit_auction@44°` `c.fit_cooperation@109°` `n.auction@62°` `n.calibrated@130°` `n.cooperation@265°` `T.cooperation@138°` | plan_hands、encode_plan、protect_closing。 | 文28@67 文29@280 |
| `policy.py` | A | 3/0 | `n.model@16` `n.unified@8` `T.unified@18` | 旧策略基础层及统一网络复用组件。 | — |
| `response.py` | D | 8/0 | `c.bench_payoff@15` `c.fit_matchup@14` `c.fit_payoff@13` `n.matchup@7` `s.deadline@18` `s.payoff@9` `T.matchup@17` `T.payoff@19` | payoff 恢复与特征，同时供 matchup。 | 文17@29 |
| `rocket.py` | B | 4/0 | `c.advisor@177°` `n.rocket_follow@10` `n.rocket_timing@10` `T.closing@18` | mode 2 最终下发给 C++，解释还用 exposure。 | 文23@28 |
| `rocket_follow.py` | B | 2/0 | `n.rocket_timing@10` `T.closing@20` | mode 2 也经过此分派层。 | 文23@29 |
| `rocket_timing.py` | B | 1/0 | `n.closing@9` | closing 顶层依赖和转发层。 | 文23@30 |
| `unified.py` | A | 3/0 | `c.distill_unified@109°` `c.train_unified@257°` `n.model@99°` | RoleTrunk / UnifiedPlayHead，旧档与 counts 双分支。 | 文25@15 文28@73 文29@311 |

#### `ddz/cli/`（68）

| 文件 | 类 | I/E | 直接来源（末尾 ↳ 表示进程调用） | 职责、保留或收敛理由 | 文档 |
|---|---|---|---|---|---|
| `__init__.py` | A | 0/0 | — | 命令包，支持 python -m。 | — |
| `advisor.py` | A | 11/2 | `T.bomb_responses@6` `T.closing@12` `T.defense@11` `T.farmers@11` `T.landlord@9` `T.landlord_paths@8` `T.live_inputs@4` `T.rules@350°` `T.search_focus@7` `T.styles@10` `T.trick_control@11` ↳ `best.sh:17` `p2_search.sh:12` | 手录、默认推荐、视觉、搜索与重载。 | 文4@342 文7@64 文29@37,111,313 |
| `arena.py` | A | 10/0 | `c.audit_chain@13` `c.champion@16` `c.check_finishes@9` `c.compare_arena@11` `c.recommended@89°` `c.tune_bids@11` `R.analysis@10` `R.diagnose@10` `T.arena@11` `T.recommended@158°` | 协议、整副校验和证据，pure 哈希锁。 | 文3@59,62 文4@294,295,297 文8@93 文26@114,117 文27@47 文28@125 文29@67,250,257,260,312 文31@358,359 |
| `auction_data.py` | D | 4/0 | `c.audit_auction@13` `c.fit_auction@12` `T.auction_pairs@5` `T.cooperation@155°` | 叫抢分叉，fit_auction 与审计共用。 | 文29@245 |
| `audit_auction.py` | D | 1/0 | `T.auction_pairs@6` | 校验叫抢分叉，保留 T.auction_pairs。 | — |
| `audit_chain.py` | A | 3/0 | `c.screen_rocket@18` `T.bomb_responses@7` `T.closing@10` | 收尾回应穷举，P6-5 计划复用 explore。 | 文22@59,60 文23@55 文29@314 |
| `audit_closing.py` | A | 3/0 | `c.audit_chain@14` `c.compare_finishes@12` `T.closing@11` | 收尾上界与回放，P6-5 计划复用。 | 文29@314 |
| `audit_cooperation.py` | D | 6/0 | `c.audit_rocket@12` `c.fit_cooperation@97°` `T.bomb_responses@8` `T.cooperation@7` `T.trick_control@12` `T.wide_pairs@6` | verify_pairs / verify_paths 供旧采集与训练检查。 | — |
| `audit_farmers.py` | D | 1/0 | `T.farmers@12` | 分组消融复核，T.farmers 还测实战提示。 | 文9@73,87 |
| `audit_landlord.py` | D | 1/0 | `T.landlord@10` | 首分歧与阶段复核，T.landlord 还测加载。 | 文10@83,102 文12@74 |
| `audit_payoff.py` | D | 1/0 | `T.payoff@11` | PASS/接牌标签审计，T.payoff 覆盖。 | 文17@25,87,90 文18@83 |
| `audit_rocket.py` | D | 1/0 | `T.bomb_responses@9` | 炸弹顺序取样，T.bomb_responses 顶层导入。 | 文22@30,58 |
| `bench_auction.py` | D | 2/0 | `c.review_auction@12` `T.auction_pairs@55°` | 分组叫抢对照，与 review_auction 成对。 | — |
| `bench_cooperation.py` | D | 2/0 | `T.recommended@11` `T.trick_control@14` | 同拍卖下重排，T.recommended 依赖。 | — |
| `bench_farmers.py` | D | 3/0 | `c.audit_farmers@10` `c.bench_cooperation@12` `T.farmers@13` | ALL、SEATS 被 bench_cooperation 取用。 | 文9@73,86 |
| `bench_focus.py` | A | 3/0 | `c.bench_paths@12` `c.distill_search@13` `t.distill@15` | paired_gaps 被 P6 直接导入。 | 文5@62,63 文29@330 |
| `bench_landlord.py` | A | 10/0 | `c.audit_landlord@10` `c.bench_cooperation@13` `c.bench_farmers@13` `c.bench_pressure@12` `c.champion@208°` `c.cooperation_data@14` `c.response_data@12` `c.screen_rocket@19` `T.landlord@11` `T.landlord_focus@117°` | public_rows / paired_games 跨脚本复用，含军师核验链。 | 文10@83,98,100 文12@71 |
| `bench_latency.py` | A | 1/0 | `T.unified@8` | P6 公开局面回放和限时基准。 | 文25@39,59,61 文26@99 文29@91,320 |
| `bench_paths.py` | C1 | 0/0 | — | 单地主分层评测，默认旧 P4 冠军。 | 文13@86 |
| `bench_payoff.py` | C2 | 0/0 | — | P4-7 对 P4-4，消费旧分片、学生和计数器。 | 文17@91 |
| `bench_pressure.py` | D | 3/0 | `c.audit_chain@15` `c.screen_rocket@20` `T.trick_control@10` | initial_stake 供 audit_chain 使用，先拆再合并。 | — |
| `bench_risk.py` | C2 | 0/0 | — | landlord3–6 校准入口，旧 fit_response 的数据上游。 | 文14@34,72,73 文15@41,79 文16@91 |
| `bench_sampler.py` | D | 1/0 | `T.sampling_p1@10` | 采样加速误差审计，T.sampling_p1 有引用。 | 文4@311,312 |
| `bench_search.py` | A | 25/0 | `c.audit_cooperation@13` `c.audit_payoff@10` `c.audit_rocket@13` `c.bench_focus@15` `c.bench_latency@13` `c.bench_paths@13` `c.bench_payoff@11` `c.bench_risk@11` `c.distill_search@14` `c.fit_response@8` `c.search_labels@9` `c.search_recall@12` `R.search_probe@15` `t.distill@16` `t.selfplay@12` `T.defense@12` `T.landlord_paths@9` `T.matchup@8` `T.opponent@9` `T.payoff@12` `T.policy_refinement@9` `T.search_focus@8` `T.search_p2@251°` `T.styles@11` `T.trick_control@13` | positions / replay 是 P6 蒸馏和测速公共依赖。 | 文6@117,118 文29@327 |
| `bench_styles.py` | D | 4/0 | `c.fit_matchup@10` `c.matchup_champion@13` `c.matchup_data@10` `c.search_labels@10` | TEAMS、TablePolicy 与 P4-8 数据和挑战共用。 | 文15@41,81 文16@93 文17@92 |
| `benchmark.py` | A | 0/0 | — | P6-0 吞吐入口，支持四档架构。 | 文25@25,64 文31@352,353 |
| `bomb_policy.py` | D | 1/0 | `T.bomb_responses@10` | 打包可选炸弹头，combine_team 的错误提示明确指向它。 | — |
| `champion.py` | D | 3/3 | `T.champion@7` `T.joint@6` `T.selfplay@6` ↳ `p4_joint.sh:19` `p4_landlord.sh:18` `p5_selfplay.sh:17` | 旧分阶段冠军管理，以子进程调用 train。 | 文7@62,71,72,73,74,79,83 文19@60,68 文24@90 文31@399 |
| `check_advisor.py` | A | 1/0 | `T.recommended@169°` | 单桌与批量一致性，推荐回归与 P6-5 计划。 | 文29@140 |
| `check_curriculum.py` | D | 1/0 | `T.curriculum@9` | P2 冻结诊断，T.curriculum 引用。 | 文8@36,90 |
| `check_finishes.py` | A | 2/0 | `T.arena@12` `T.finishes@10` | 公开收尾审计，arena 和 finishes 测试复用。 | 文4@116,296 |
| `check_opponents.py` | A | 3/0 | `c.arena@81°` `c.paired_search@20` `T.opponents@12` | 外部裁判与适配器核对，搜索协议锁。 | 文4@285,286 文31@357 |
| `check_signal.py` | D | 1/0 | `T.signal@8` | PPO 信号诊断，保留 T.signal。 | 文4@179,313,314 |
| `combine_team.py` | B | 13/0 | `c.bench_cooperation@149°` `c.bench_pressure@13` `c.bomb_policy@12` `c.screen_rocket@21` `T.auction_pairs@56°` `T.bid_strength@7` `T.bomb_responses@11` `T.closing@13` `T.evidence@5` `T.holding@9` `T.recommended@10` `T.trick_control@15` `T.wide_pairs@7` | 组装/检查专项队伍，推荐测试与打包工具依赖。 | — |
| `compare_arena.py` | A | 2/0 | `R.analysis@11` `T.arena@13` | 整副配对差与协议一致性，晋级分析直接用。 | 文4@299 文26@55,83,119,122 文27@47 文29@67 |
| `compare_finishes.py` | D | 0/0 | — | 两份牌谱的首次收尾变化，合并进收尾审计。 | — |
| `cooperation_data.py` | A | 19/0 | `c.auction_data@14` `c.audit_cooperation@14` `c.audit_rocket@14` `c.bench_auction@17` `c.bench_cooperation@14` `c.bomb_policy@13` `c.check_advisor@13` `c.combine_team@10` `c.fit_cooperation@14` `c.fit_preference@14` `c.review_cooperation@13` `c.screen_rocket@22` `T.auction_pairs@7` `T.bomb_responses@12` `T.cooperation@8` `T.evidence@6` `T.holding@10` `T.trick_control@16` `T.wide_pairs@8` | check_advisor 取 play，且仍为旧打包提供 SOURCE。 | 文22@46 文29@245 |
| `distill_search.py` | A | 2/0 | `t.distill@17` `T.policy_refinement@8` | confirmed 是 P6 标签判定依赖。 | 文11@52,75 文29@245,327,351 |
| `distill_unified.py` | A | 1/0 | `T.distill_unified@5` | P6 双档蒸馏、refine 及成对导出。 | 文26@73,96,97 文28@71,138 文29@328 |
| `fit_auction.py` | D | 2/0 | `c.bench_auction@18` `c.combine_team@11` | combine_team 直接取 restore，拟拆恢复与优化。 | — |
| `fit_cooperation.py` | D | 8/0 | `c.audit_rocket@15` `c.bench_cooperation@15` `c.bomb_policy@14` `c.combine_team@12` `c.fit_preference@15` `c.inspect_pairs@11` `T.evidence@7` `T.trick_control@17` | restore 与 split 被打包和审计复用。 | — |
| `fit_matchup.py` | D | 1/0 | `T.matchup@9` | P4-8 目标及验证，T.matchup 仍用。 | 文18@35,85 |
| `fit_opponent.py` | C2 | 0/0 | — | 只训练 farmer_counts_v1 估计器。 | 文14@11,71 |
| `fit_payoff.py` | D | 2/0 | `c.bench_payoff@12` `T.payoff@13` | 旧收益蒸馏与指标，T.payoff 仍用。 | 文17@31,88 |
| `fit_preference.py` | C2 | 0/0 | — | 仅拟合旧 farmer_head，保留底层 t.preference。 | — |
| `fit_response.py` | D | 1/0 | `T.defense@13` | 从旧 landlord4 牌谱拟合，T.defense 直接用。 | 文16@24,90 |
| `inspect_pairs.py` | D | 3/0 | `c.audit_rocket@16` `T.trick_control@18` `T.wide_pairs@9` | 首次交换、控制统计与火箭审计。 | — |
| `landlord_data.py` | A | 5/0 | `c.audit_cooperation@15` `c.cooperation_data@15` `c.response_data@13` `T.farmers@14` `T.landlord@12` | best 是 response_data 和 cooperation_data 的共享依赖。 | 文9@71,84 文10@80,96 |
| `matchup_champion.py` | D | 2/0 | `c.advisor@366°` `T.matchup@10` | advisor 选择 matchup-champion 时会导入。 | 文18@12,57,86,87 |
| `matchup_data.py` | D | 2/0 | `c.fit_matchup@11` `T.matchup@11` | seeds_for、分片协议被 fit_matchup 复用。 | 文18@16,82 |
| `opponent_data.py` | C2 | 0/0 | — | 产出 data.json 和编号分片，旧估计器上游。 | 文14@9,70 |
| `paired_search.py` | A | 2/0 | `R.analysis@14` `T.paired_search@4` | 当前搜索验收与 verify_block。未跟踪。 | 文29@87 |
| `play.py` | A | 1/0 | `T.rules@373°` | 交互入口，T.rules 覆盖。 | — |
| `prepare_opponents.py` | A | 0/0 | — | 外部资产初始化，x.assets 错误提示指向它。 | 文4@279 文31@356 |
| `recommended.py` | B | 2/0 | `c.advisor@63°` `T.recommended@9` | v1 发布、校验、回退与 team_label。 | 文29@34,109,123,126,127,133 |
| `response_data.py` | A | 10/0 | `c.audit_auction@15` `c.audit_closing@12` `c.audit_cooperation@16` `c.audit_payoff@11` `c.bench_pressure@14` `c.compare_finishes@13` `c.cooperation_data@16` `c.matchup_data@11` `c.review_cooperation@14` `T.payoff@14` | results 被收尾审计与 cooperation_data 复用。 | 文17@16,86,89 |
| `review_auction.py` | D | 0/0 | — | 复用 review_cooperation.replay，旧叫抢验账。 | — |
| `review_cooperation.py` | D | 4/0 | `c.bench_pressure@15` `c.review_auction@13` `c.screen_rocket@23` `T.trick_control@19` | 旧牌谱回放、首分歧分析，多入口引用。 | — |
| `screen_rocket.py` | D | 1/0 | `T.bomb_responses@13` | 计划筛查与 verify_team，T.bomb_responses 引用。 | 文23@46,56 |
| `search_arena.py` | A | 3/0 | `c.bench_styles@14` `c.matchup_champion@14` `T.search_p2@252°` | 匹配控制桌与单席搜索，play 供旧挑战使用。 | 文6@119 文13@87 文14@74 文15@82 文16@94 文17@93 |
| `search_labels.py` | D | 1/0 | `T.matchup@12` | landlord4 专用，T.matchup 复用 select。 | 文18@29,84 文29@328 |
| `search_recall.py` | A | 0/0 | — | 策略候选召回与更宽搜索对照。 | 文5@64 文6@121 |
| `train.py` | A | 2/4 | `T.curriculum@10` `T.resume@144°` ↳ `train.bat:21` `p1_trial.sh:41` `p2_trial.sh:38` `c.champion:130` | train.bat 的真实入口，兼容 joint 和 P5。 | 文2@46 文3@33,35 文4@323,324,325,326,327,328,331 文8@18,103 文19@66 文30@153 文31@354,355 文32@63 |
| `train_landlord.py` | D | 3/0 | `c.fit_preference@16` `T.farmers@15` `T.landlord@13` | 旧角色头训练，两个角色测试与偏好入口引用。 | 文9@71,85 文10@81,97 |
| `train_unified.py` | A | 1/0 | `T.unified@9` | P6 冷启动、轮换、续训与恢复。 | 文27@59,92 文28@93,144 文29@199,220,231,234,236 |
| `trial_report.py` | D | 3/2 | `c.champion@16` `T.curriculum@236°` `T.resume@145°` ↳ `p1_trial.sh:56` `p2_trial.sh:52` | champion 和两代试验入口复用。 | 文4@329,334 文8@89 |
| `tune_bids.py` | D | 1/0 | `T.policy_refinement@11` | 单叫抢输出校准，和蒸馏共用测试文件。 | 文11@40,74 |
| `vision.py` | A | 1/0 | `c.advisor@417°` | 由 advisor 在 --screen 或 --video 时延迟导入。 | 文29@114 |

#### `ddz/train/`（18）

| 文件 | 类 | I/E | 直接来源（末尾 ↳ 表示进程调用） | 职责、保留或收敛理由 | 文档 |
|---|---|---|---|---|---|
| `__init__.py` | A | 0/0 | — | 导入即引入 checkpoint、collector、league、learner。 | — |
| `arena.py` | A | 80/0 | `bots@226°` `c.advisor@72°` `c.arena@21` `c.auction_data@18` `c.audit_chain@18` `c.audit_farmers@13` `c.audit_landlord@12` `c.audit_payoff@12` `c.audit_rocket@18` `c.bench_auction@23` `c.bench_cooperation@23` `c.bench_farmers@17` `c.bench_focus@22` `c.bench_landlord@15` `c.bench_latency@20` `c.bench_paths@18` `c.bench_payoff@18` `c.bench_pressure@17` `c.bench_risk@18` `c.bench_sampler@17` `c.bench_search@19` `c.bench_styles@20` `c.bomb_policy@17` `c.champion@18` `c.check_advisor@19` `c.check_curriculum@20` `c.check_finishes@11` `c.check_opponents@19` `c.check_signal@19` `c.combine_team@18` `c.compare_arena@12` `c.compare_finishes@15` `c.cooperation_data@24` `c.distill_search@20` `c.distill_unified@20` `c.fit_matchup@16` `c.fit_payoff@14` `c.fit_preference@19` `c.landlord_data@17` `c.matchup_champion@19` `c.matchup_data@14` `c.opponent_data@11` `c.paired_search@29` `c.recommended@13` `c.response_data@16` `c.review_auction@16` `c.review_cooperation@19` `c.screen_rocket@26` `c.search_arena@19` `c.search_labels@15` `c.search_recall@15` `c.train_landlord@18` `c.train_unified@21` `c.tune_bids@12` `R.analysis@13` `R.diagnose@11` `R.search_probe@13` `t.distill@30` `T.arena@16` `T.auction_pairs@58°` `T.bid_strength@13` `T.bomb_responses@20` `T.closing@21` `T.curriculum@13` `T.evidence@12` `T.farmers@20` `T.finishes@16` `T.holding@15` `T.joint@15` `T.landlord@17` `T.landlord_focus@10` `T.opponents@17` `T.paired_search@5` `T.payoff@23` `T.policy_refinement@13` `T.recommended@17` `T.signal@10` `T.trick_control@25` `T.unified@20` `T.wide_pairs@16` | load_policy、greedy、play_batch、配对和回放。 | 文29@13,40,248,312 |
| `auction.py` | D | 2/0 | `c.fit_auction@16` `T.auction_pairs@11` | 旧叫抢监督目标，随 fit_auction 收敛。 | — |
| `champion.py` | B | 26/0 | `c.auction_data@19` `c.audit_chain@19` `c.audit_closing@14` `c.audit_cooperation@21` `c.audit_rocket@19` `c.bench_auction@24` `c.bench_cooperation@24` `c.bench_pressure@18` `c.bomb_policy@18` `c.champion@17` `c.check_advisor@20` `c.combine_team@19` `c.compare_finishes@16` `c.cooperation_data@25` `c.fit_auction@17` `c.fit_cooperation@17` `c.fit_preference@20` `c.inspect_pairs@16` `c.recommended@14` `c.review_auction@17` `c.review_cooperation@20` `c.screen_rocket@27` `T.champion@9` `T.joint@14` `T.landlord_focus@9` `T.selfplay@113°` | recommended 从此取 RULE、atomic_json，先拆基础工具。 | 文7@83 文29@59 |
| `checkpoint.py` | A | 40/0 | `c.auction_data@20` `c.benchmark@62°` `c.bomb_policy@19` `c.check_curriculum@21` `c.check_signal@20` `c.combine_team@20` `c.cooperation_data@26` `c.distill_search@21` `c.distill_unified@21` `c.fit_auction@18` `c.fit_cooperation@18` `c.fit_preference@21` `c.train@26` `c.train_landlord@19` `c.train_unified@22` `c.tune_bids@13` `t.__init__@1` `t.champion@19` `T.arena@17` `T.auction_pairs@59°` `T.bid_strength@14` `T.bomb_responses@21` `T.champion@10` `T.closing@22` `T.curriculum@14` `T.evidence@13` `T.farmers@21` `T.holding@16` `T.joint@16` `T.landlord@18` `T.landlord_focus@11` `T.long_league@11` `T.recommended@18` `T.resume@12` `T.selfplay@11` `T.signal@11` `T.training@8` `T.trick_control@26` `T.unified@21` `T.wide_pairs@17` | 保存策略字段及训练恢复状态，严格校验。 | 文2@52 文29@222 文32@63 |
| `collector.py` | A | 21/0 | `c.bench_sampler@16` `c.benchmark@14` `c.check_curriculum@22` `c.check_signal@21` `c.train@27` `c.train_unified@23` `t.__init__@2` `t.champion@20` `t.checkpoint@15` `t.landlord_focus@6` `t.learner@19` `T.champion@11` `T.curriculum@15` `T.joint@17` `T.landlord_focus@12` `T.long_league@12` `T.resume@13` `T.sampling_p1@13` `T.selfplay@12` `T.signal@12` `T.training@9` | 采样与 TrainBatch，MixedCollector 基类。 | — |
| `cooperation.py` | D | 10/0 | `c.audit_rocket@20` `c.fit_cooperation@19` `c.inspect_pairs@17` `t.preference@10` `T.bomb_responses@22` `T.cooperation@12` `T.evidence@14` `T.holding@17` `T.trick_control@27` `T.wide_pairs@18` | 监督分组、收益和损失，旧打包链与测试仍用。 | — |
| `curriculum.py` | A | 10/0 | `c.check_curriculum@23` `c.train@28` `c.train_unified@24` `t.champion@21` `t.checkpoint@16` `t.learner@21` `T.curriculum@16` `T.joint@18` `T.landlord_focus@13` `T.unified@22` | TrainingPlan、学习率与价值掩码。 | 文8@13 |
| `distill.py` | A | 4/0 | `c.distill_unified@19` `c.train_unified@25` `T.distill_unified@7` `T.unified@23` | 真实对手、搜索标签、蒸馏、冷启动配对。 | 文26@69 文29@218,245,328 |
| `eval_fast.py` | A | 2/0 | `c.train@29` `T.resume@14` | 旧训练快速评估与故障回归。 | 文2@46,68 |
| `faults.py` | A | 7/0 | `c.arena@22` `c.train@30` `t.arena@20` `t.collector@16` `t.eval_fast@13` `T.arena@18` `T.resume@15` | 训练与竞技场共享 LivenessFault。 | — |
| `landlord_focus.py` | B | 3/0 | `c.train@33` `t.learner@20` `T.landlord_focus@14` | learner 顶层导入 anchor_penalty / focus_weights。 | 文12@14 |
| `league.py` | A | 25/0 | `c.auction_data@21` `c.benchmark@15` `c.check_signal@22` `c.cooperation_data@27` `c.distill_search@22` `c.landlord_data@18` `c.matchup_data@15` `c.opponent_data@12` `c.response_data@17` `c.train@31` `c.train_unified@26` `t.__init__@3` `t.champion@23` `t.checkpoint@17` `t.distill@31` `t.selfplay@18` `T.champion@12` `T.curriculum@17` `T.joint@20` `T.landlord_focus@15` `T.long_league@13` `T.resume@16` `T.selfplay@13` `T.signal@13` `T.training@10` | deal_seed 和联赛快照，历史与 P6 共用。 | 文2@72 文24@87 文29@241,245 |
| `learner.py` | A | 19/0 | `c.benchmark@16` `c.check_curriculum@24` `c.check_signal@23` `c.train@32` `c.train_unified@27` `t.__init__@4` `t.champion@22` `t.checkpoint@18` `t.distill@32` `T.champion@13` `T.curriculum@18` `T.joint@19` `T.landlord_focus@16` `T.long_league@14` `T.resume@17` `T.selfplay@14` `T.signal@14` `T.training@11` `T.unified@25` | PPO、KL 与 partner 辅助损失。 | 文1@140 文2@60 文8@14 文24@88 文29@175 文32@64 |
| `paired_data.py` | D | 7/0 | `c.audit_auction@14` `c.audit_cooperation@22` `c.audit_rocket@21` `c.fit_auction@13` `c.fit_cooperation@13` `c.fit_preference@13` `c.inspect_pairs@18` | 统一分片读写校验，供旧 audit/fit。 | — |
| `preference.py` | D | 2/0 | `c.fit_preference@22` `T.cooperation@106°` | 农民偏好目标，T.cooperation 局部导入。 | — |
| `sampling.py` | A | 3/0 | `c.bench_sampler@16` `t.collector@18` `T.sampling_p1@14` | 采样器、加速和分桶。 | — |
| `selfplay.py` | D | 3/0 | `c.champion@59°` `c.train@251°` `T.selfplay@10` | P5 回放蒸馏，train/champion 显式分支仍在。 | 文24@89 |

#### `ddz/search/`（12）

| 文件 | 类 | I/E | 直接来源（末尾 ↳ 表示进程调用） | 职责、保留或收敛理由 | 文档 |
|---|---|---|---|---|---|
| `__init__.py` | A | 0/0 | — | 公开搜索接口，导入时加载 deadline 等。 | — |
| `candidates.py` | A | 5/0 | `c.search_recall@13` `s.__init__@1` `s.deadline@20` `T.landlord_paths@14` `T.search@14` | 根候选与强制召回。 | 文29@313,329 |
| `deadline.py` | A | 31/0 | `c.advisor@15` `c.bench_focus@17` `c.bench_latency@18` `c.bench_paths@14` `c.bench_payoff@16` `c.bench_risk@13` `c.bench_search@17` `c.bench_styles@18` `c.check_advisor@18` `c.distill_search@18` `c.fit_matchup@15` `c.matchup_champion@17` `c.paired_search@27` `c.search_arena@17` `c.search_labels@13` `c.search_recall@14` `R.search_probe@16` `s.__init__@2` `s.watchdog@14` `t.distill@28` `t.selfplay@17` `T.deadline@11` `T.defense@16` `T.finishes@15` `T.landlord_paths@13` `T.matchup@18` `T.opponent@13` `T.payoff@20` `T.search_focus@11` `T.search_p2@14` `T.styles@16` | SearchPolicy、配置、限时调度与回退。 | 文2@74 文13@15 文15@15 文16@18 文29@118,313,329 |
| `defense.py` | D | 5/0 | `c.bench_payoff@17` `c.bench_risk@14` `s.deadline@21` `s.payoff@10` `T.defense@18` | 防守分析，deadline 与 payoff 顶层依赖。 | 文16@16 |
| `endgame.py` | A | 9/0 | `c.bench_focus@18` `c.bench_paths@15` `c.bench_risk@15` `c.distill_search@19` `s.__init__@3` `s.deadline@23` `t.distill@29` `T.search@15` `T.search_p2@16` | 残局触发与批量求解。 | — |
| `landlord.py` | A | 10/0 | `c.advisor@16` `c.bench_paths@16` `c.bench_risk@16` `c.fit_response@9` `s.deadline@24` `s.defense@7` `s.styles@10` `T.landlord_paths@16` `T.opponent@15` `T.styles@18` | advisor 也直接取 BOMBS，拆开常量与旧路径。 | 文13@13 文15@13 |
| `opponent.py` | D | 2/0 | `s.deadline@26` `T.opponent@16` | 持牌推断，deadline 顶层导入。 | 文14@11 |
| `payoff.py` | D | 2/0 | `s.deadline@27` `T.payoff@22` | 收益提议，deadline 顶层导入。 | 文17@33 文18@39 |
| `rollout.py` | A | 7/0 | `c.bench_focus@19` `R.search_probe@18` `s.__init__@4` `s.deadline@28` `T.defense@20` `T.search@16` `T.search_p2@17` | 原生批量续打与 GRU 缓存。 | 文14@28 文16@20 文29@353 |
| `sampler.py` | A | 10/0 | `c.advisor@17` `c.bench_focus@20` `c.bench_search@18` `s.__init__@5` `s.deadline@30` `s.opponent@10` `T.landlord_paths@162°` `T.opponent@17` `T.search@17` `T.search_p2@18` | 信念采样、枚举和统计。 | — |
| `styles.py` | D | 4/0 | `s.deadline@29` `s.defense@8` `s.rollout@13` `T.styles@19` | rollout / defense / deadline 均静态引用。 | 文15@25 |
| `watchdog.py` | A | 12/0 | `c.advisor@18` `c.bench_focus@21` `c.bench_latency@19` `c.bench_paths@17` `c.bench_risk@17` `c.bench_styles@19` `c.matchup_champion@18` `c.paired_search@28` `c.search_arena@18` `c.search_labels@14` `R.search_probe@17` `T.search_p2@19` | TimedSearch 进程、超时与局部结果。 | 文29@119,313 |

#### `ddz/eval/`（6）

| 文件 | 类 | I/E | 直接来源（末尾 ↳ 表示进程调用） | 职责、保留或收敛理由 | 文档 |
|---|---|---|---|---|---|
| `__init__.py` | A | 0/0 | — | 可选外部评测包。 | — |
| `assets.py` | A | 60/0 | `c.arena@18` `c.auction_data@16` `c.audit_chain@16` `c.audit_closing@13` `c.audit_farmers@11` `c.audit_landlord@11` `c.bench_auction@20` `c.bench_cooperation@16` `c.bench_farmers@14` `c.bench_landlord@13` `c.bench_latency@15` `c.bench_payoff@14` `c.bench_pressure@16` `c.bench_risk@12` `c.bench_sampler@15` `c.bench_search@16` `c.bomb_policy@15` `c.check_advisor@17` `c.check_curriculum@16` `c.check_opponents@17` `c.check_signal@16` `c.combine_team@13` `c.compare_finishes@14` `c.cooperation_data@17` `c.distill_unified@18` `c.fit_auction@14` `c.fit_cooperation@15` `c.fit_matchup@12` `c.fit_payoff@12` `c.fit_preference@17` `c.inspect_pairs@12` `c.landlord_data@14` `c.matchup_champion@15` `c.matchup_data@12` `c.paired_search@23` `c.prepare_opponents@14` `c.response_data@15` `c.review_auction@14` `c.review_cooperation@15` `c.screen_rocket@24` `c.search_arena@16` `c.search_labels@11` `c.train_landlord@14` `c.train_unified@19` `R.analysis@12` `R.diagnose@9` `R.search_probe@14` `t.champion@14` `t.distill@20` `t.selfplay@14` `x.douzero@9` `x.perfect@10` `x.public@9` `T.matchup@14` `T.opponents@16` `T.payoff@16` `T.recommended@12` `T.selfplay@7` `T.trick_control@20` `T.unified@12` | 三家内容指纹与运行时校验。 | 文4@28 文26@79 |
| `douzero.py` | A | 19/0 | `c.arena@165°` `c.bench_cooperation@17` `c.bench_farmers@15` `c.bench_landlord@14` `c.bench_styles@17` `c.check_curriculum@17` `c.check_opponents@120°` `c.cooperation_data@18` `c.landlord_data@15` `c.matchup_champion@16` `c.matchup_data@13` `c.paired_search@24` `c.search_labels@12` `c.train@63°` `R.diagnose@91°` `R.search_probe@32°` `t.distill@21` `T.opponents@142°` `T.unified@13` | ADP/WP，runpy 读取上游 models.py。 | — |
| `perfect.py` | A | 9/0 | `c.arena@161°` `c.bench_farmers@100°` `c.bench_landlord@169°` `c.check_opponents@121°` `c.paired_search@25` `R.diagnose@92°` `R.search_probe@31°` `t.distill@22` `T.opponents@139°` | 启动独立 CPU worker 并校验运行时。 | — |
| `perfect_worker.py` | A | 0/1 | — ↳ `x.perfect:12/32` | 由 x.perfect 按脚本路径启动，不能按零 import 删除。 | — |
| `public.py` | A | 13/0 | `c.arena@18` `c.audit_auction@16` `c.bench_auction@21` `c.bench_cooperation@18` `c.check_opponents@17` `c.cooperation_data@19` `c.paired_search@26` `c.train_unified@20` `t.arena@16` `t.distill@23` `x.douzero@9` `x.perfect@10` `T.opponents@16` | 公开输入与共同叫抢 fixed_bid。 | — |

#### `ddz/env/`（7）

| 文件 | 类 | I/E | 直接来源（末尾 ↳ 表示进程调用） | 职责、保留或收敛理由 | 文档 |
|---|---|---|---|---|---|
| `__init__.py` | A | 0/0 | — | 统一导出 Env、类型、规则。 | — |
| `types.py` | A | 76/0 | `bots@11` `c.advisor@12` `c.auction_data@15` `c.audit_rocket@17` `c.bench_auction@19` `c.bench_focus@16` `c.bench_latency@14` `c.bench_payoff@13` `c.bench_search@15` `c.bench_styles@16` `c.check_advisor@16` `c.check_curriculum@15` `c.check_signal@15` `c.distill_search@15` `c.landlord_data@13` `c.opponent_data@10` `c.paired_search@22` `c.play@14` `c.response_data@14` `c.search_arena@15` `e.__init__@1` `e.env@9` `e.finish@8` `e.public_tracker@10` `e.replay@10` `e.rules@10` `n.export@9` `n.model@11` `n.unified@7` `o.encoder@10` `R.search_probe@21` `s.candidates@8` `s.deadline@15` `s.defense@6` `s.endgame@8` `s.landlord@9` `s.opponent@8` `s.payoff@7` `s.rollout@9` `s.sampler@9` `s.styles@9` `t.arena@15` `t.collector@14` `t.distill@19` `t.learner@14` `t.sampling@9` `t.selfplay@13` `v.reader@10` `v.table@8` `T.closing@15` `T.cooperation@77°` `T.deadline@9` `T.defense@14` `T.farmers@16` `T.finishes@13` `T.hand_after@9` `T.history_replay@7` `T.joint@8` `T.landlord@14` `T.landlord_focus@4` `T.landlord_paths@11` `T.live_inputs@7` `T.matchup@13` `T.opponent@10` `T.opponents@15` `T.payoff@15` `T.privacy@8` `T.returns@8` `T.rules@10` `T.search@12` `T.search_focus@9` `T.search_p2@12` `T.styles@13` `T.unified@15` `T.vision@10` `T.wide_pairs@10` | Action、ActorBatch、PolicyView、CSR 等输入边界。 | — |
| `env.py` | A | 23/0 | `c.bench_search@14` `c.bench_styles@15` `c.check_advisor@14` `c.check_opponents@16` `c.paired_search@21` `c.play@12` `c.search_arena@14` `e.__init__@28` `e.replay@9` `t.arena@13` `t.eval_fast@10` `T.arena@14` `T.csr@5` `T.deadline@8` `T.history_replay@6` `T.opponents@13` `T.privacy@7` `T.resume@10` `T.returns@6` `T.rules@8` `T.search@9` `T.search_p2@11` `T.unified@14` | Env 封装原生发牌、观测与 step。 | — |
| `public_tracker.py` | A | 6/0 | `c.advisor@10` `c.check_advisor@15` `v.table@6` `T.live_inputs@5` `T.rules@153°` `T.search@10` | 手录与视觉共用的公开状态机。 | — |
| `finish.py` | A | 5/0 | `c.arena@16` `c.check_finishes@10` `s.deadline@14` `t.arena@14` `T.finishes@11` | best_finish / guard_picks，策略与验收共用。 | 文4@116 文29@298 |
| `replay.py` | A | 1/0 | `T.returns@7` | 独立回放与收益核查，保留验证基准。 | — |
| `rules.py` | A | 31/0 | `c.advisor@11` `c.arena@17` `c.benchmark@12` `c.check_curriculum@14` `c.check_signal@14` `c.play@13` `c.train@22` `c.train_unified@18` `e.__init__@15` `e.public_tracker@9` `n.critic@9` `n.joint@10` `t.checkpoint@11` `t.distill@18` `t.league@14` `t.learner@13` `v.table@7` `T.bid_strength@8` `T.closing@14` `T.curriculum@11` `T.finishes@12` `T.hand_after@8` `T.hand_plan@7` `T.joint@7` `T.landlord_paths@10` `T.live_inputs@6` `T.opponents@14` `T.rules@9` `T.search@11` `T.styles@12` `T.vision@9` | RuleSpec、牌面解析、分数支持集。 | — |

#### `ddz/obs/`（4）

| 文件 | 类 | I/E | 直接来源（末尾 ↳ 表示进程调用） | 职责、保留或收敛理由 | 文档 |
|---|---|---|---|---|---|
| `__init__.py` | A | 0/0 | — | 导出编码器和 CSR 操作。 | — |
| `csr.py` | A | 28/0 | `bots@14` `c.bench_cooperation@22` `c.check_curriculum@19` `c.check_signal@18` `c.distill_search@16` `c.train_landlord@17` `n.calibrated@10` `n.export@10` `n.farmers@9` `n.landlord@9` `n.model@17` `o.__init__@10` `R.search_probe@20` `s.rollout@12` `t.arena@18` `t.collector@17` `t.distill@26` `t.learner@18` `t.preference@9` `t.sampling@12` `t.selfplay@15` `T.bomb_responses@19` `T.cooperation@79°` `T.csr@7` `T.joint@12` `T.landlord_focus@8` `T.unified@24` `T.wide_pairs@15` | 分段采样、log-softmax 与熵。 | — |
| `encoder.py` | A | 23/0 | `bots@15` `c.bench_latency@17` `c.distill_search@17` `n.auction@8` `n.cooperation@10` `n.critic@10` `n.export@11` `n.farmers@10` `n.history_cache@9` `n.landlord@10` `n.model@18` `n.response@11` `o.__init__@2` `s.deadline@19` `t.distill@27` `t.eval_fast@12` `t.selfplay@16` `T.csr@13` `T.hand_after@11` `T.history_replay@9` `T.privacy@10` `T.returns@10` `T.unified@19` | 观测和合法动作展开，连接 C++。 | — |
| `schema.py` | A | 13/0 | `c.arena@20` `c.train@25` `n.critic@11` `n.history@10` `n.joint@15` `n.model@19` `n.policy@7` `n.unified@9` `o.__init__@1` `t.arena@19` `t.checkpoint@14` `t.league@16` `T.joint@13` | 特征维数及 encoder_hash 契约。 | — |

#### `ddz/vision/`（4）

| 文件 | 类 | I/E | 直接来源（末尾 ↳ 表示进程调用） | 职责、保留或收敛理由 | 文档 |
|---|---|---|---|---|---|
| `__init__.py` | A | 0/0 | — | 可选视觉包边界。 | — |
| `reader.py` | A | 4/0 | `c.vision@12` `v.source@13` `v.table@9` `T.vision@11` | TableReader 读取同目录 glyphs.png。 | — |
| `source.py` | A | 2/0 | `c.vision@13` `T.vision@12` | 视频与 Windows capture.ps1 帧源。 | 文29@120 |
| `table.py` | A | 2/0 | `c.vision@14` `T.vision@13` | VisionTable 去抖、行动确认和手工纠错。 | 文29@114 |

#### `ddz/`（2）

| 文件 | 类 | I/E | 直接来源（末尾 ↳ 表示进程调用） | 职责、保留或收敛理由 | 文档 |
|---|---|---|---|---|---|
| `__init__.py` | A | 0/0 | — | 包版本与命名空间。 | — |
| `bots.py` | A | 12/0 | `c.play@11` `c.train@21` `t.eval_fast@9` `T.deadline@7` `T.farmers@10` `T.history_replay@5` `T.landlord@8` `T.resume@9` `T.returns@5` `T.rules@7` `T.search@8` `T.search_p2@10` | HeuristicBot 等供 play、快速评测和规则对照。 | — |

`ddz/cli/` 的 68 个文件中，除包初始化和 `vision.py` 外均有 `__main__` 入口。零入度的 `benchmark`、`prepare_opponents`、`search_recall` 分别覆盖 P6 吞吐、外部资产和候选召回，故保留。`combine_team.py:136` 指向 bomb_policy，`eval/assets.py:47,67` 提示 prepare_opponents，`cli/champion.py:258–259` 动态提示两个恢复脚本。这是提示文本，表内未算执行边。

### 1.4 工具、配置、原生桥接与资源

**tools/ 全部 17 项**。脚本入度只计其他文件实际启动它的次数（按来源去重），不含自述用法。右侧冒号后的行号位于本行工具内。

| 文件 | 类 | 入度与启动方 | 调用或产物 | 文档 |
|---|---|---|---|---|
| `best.sh` | A | 1 · `advisor.bat:14` | c.advisor:17，recommended / none / cpu，允许 DDZ_CHECKPOINT。 | 文20@16,19,42 文21@5,10,105 文22@62 文23@58 文25@46 文27@51 文28@127 文29@38,112,130,131 文30@13,107,109,111,126,129,131 |
| `build_vision_templates.py` | A | 0 | 独立维护工具。用指定原视频生成 glyphs.png，重建会写入源码目录。 | 文30@146 |
| `landlord.sh` | C2 | 0 | p2_search.sh:6，指定 landlord-1217/full/landlord.pt 与 none。 | 文9@13 文10@10,13 |
| `p1_trial.sh` | C1 | 0 | c.train:41 → c.trial_report:56，P1 加速消融。 | 文4@259,262,263 文32@76 |
| `p2_search.sh` | D | 9 · `landlord.sh` `team.sh` `p4_paths.sh` `p4_risk.sh` `p4_styles.sh` `p4_defense.sh` `p4_payoff.sh` `p4_matchup.sh` `p4_matchup_champion.sh` | c.advisor:12，用旧 decay-2h 冠军，可覆盖。9 个入口均由第 6 行转发。 | 文5@8 文6@8,14 文11@81 文32@78 |
| `p2_trial.sh` | C1 | 0 | c.train:38 → c.trial_report:52，P2 课程试验。 | 文8@80 文32@78 |
| `p4_defense.sh` | C2 | 0 | p2_search.sh:6，landlord6。 | 文16@7,96 |
| `p4_joint.sh` | D | 0 | c.champion:19，旧 joint 起点。c.champion:258 还提示恢复。 | 文19@40,46,51,52,53,54,56 |
| `p4_landlord.sh` | C2 | 0 | c.champion:18，P4 stage05 起点，--landlord-only。 | 文12@24,25,26,27,29 |
| `p4_matchup.sh` | C2 | 0 | p2_search.sh:6，landlord8。 | 文18@10 |
| `p4_matchup_champion.sh` | C2 | 0 | p2_search.sh:6，matchup-champion。 | 文18@9 |
| `p4_paths.sh` | C1 | 0 | p2_search.sh:6，landlord3。 | 文13@6,9 文14@5 |
| `p4_payoff.sh` | C2 | 0 | p2_search.sh:6，landlord7。 | 文17@7,10 |
| `p4_risk.sh` | C2 | 0 | p2_search.sh:6，landlord4。 | 文14@5 文15@5 文16@8 文17@8 文18@11 |
| `p4_styles.sh` | C2 | 0 | p2_search.sh:6，landlord5。 | 文15@5 |
| `p5_selfplay.sh` | D | 0 | c.champion:17，--p5-from。c.champion:258 还提示恢复。 | 文24@46,52,55,64,69,70,71,72,73,74,82 |
| `team.sh` | C2 | 0 | p2_search.sh:6，指定 farmers-1217/full/team.pt 与 none。 | 文9@10,13,67 文12@28 文19@8,55 文24@75 |

根入口均保留 A。`advisor_cv.bat` 无其他脚本启动，转发 `--screen` 给 `advisor.bat`（后者入度 1），再进 best.sh。`train.bat:21–23` 独立启动旧训练，传 local_5080 与 classic_rob_v1。三个 bat 均有 README 用例。`tools/p2_search.sh` 是 9 个旧入口共同转发器，任何一批都不连带删除。`tools/build_vision_templates.py:57` 只用于重建模板，人工运行会写回资源，验证期间不调用。

**configs/ 全部 17 项**。YAML 无 Python import 入度。R 是按本仓配置路径能够打开该文件的直接读取模块数，规则、架构、搜索分别按 `{rule_id}.yaml`、`arch_{arch_profile}.yaml`、`{profile_id}.yaml` 拼接。L 是 Python 源中精确出现对应 ID 或配置路径的不同文件数，附首次出现行，包含默认值、choices、比较、记录键和测试，并不表示逐个打开。命令行透传、内嵌 arch_cfg 和 C++ 规则字符串均可能绕过 YAML。

| 文件 | 类 | R · 读取点 | L · 精确字面量来源 | 额外引用或条件 | 文档 |
|---|---|---|---|---|---|
| `adaptive3.yaml` | A | 1 · `s.deadline:116` | 12 · `c.advisor@707` `c.bench_focus@100` `c.bench_latency@109` `c.distill_search@130` `c.paired_search@215` `c.search_arena@94` `c.search_recall@90` `t.distill@79` `R.search_probe@25` `R.analysis@193` `T.search_focus@38` `T.search_p2@33` | P6 标签与验收指定，协议固化。p2_search.sh:12 也选它。 | 文25@39 文29@118 |
| `arch_large_v1.yaml` | A | 1 · `n.model:50` | 19 · `bots@205` `c.advisor@703` `c.benchmark@196` `c.champion@130` `c.check_curriculum@145` `c.check_signal@159` `c.play@315` `c.train@555` `n.model@48` `t.champion@47` `T.csr@68` `T.distill_unified@15` `T.hand_after@39` `T.joint@134` `T.landlord@96` `T.privacy@13` `T.returns@15` `T.search_p2@112` `T.unified@89` | P5 同架构训练与默认选择。best、p1_trial、p2_trial、train.bat 指定。带 arch_cfg 的策略自描述。 | — |
| `arch_small_v1.yaml` | A | 1 · `n.model:50` | 42 · `c.advisor@703` `c.benchmark@196` `c.play@315` `c.train@555` `T.arena@70` `T.auction_pairs@25` `T.bid_strength@55` `T.bomb_responses@28` `T.champion@118` `T.closing@47` `T.cooperation@54` `T.curriculum@39` `T.deadline@16` `T.defense@92` `T.evidence@43` `T.farmers@25` `T.finishes@58` `T.holding@65` `T.joint@25` `T.landlord@22` `T.landlord_focus@58` `T.landlord_paths@27` `T.live_inputs@46` `T.long_league@20` `T.matchup@118` `T.opponent@106` `T.payoff@34` `T.policy_refinement@60` `T.recommended@26` `T.resume@24` `T.returns@26` `T.rules@412` `T.sampling_p1@18` `T.search@242` `T.search_focus@27` `T.search_p2@32` `T.selfplay@21` `T.signal@44` `T.styles@113` `T.training@39` `T.trick_control@141` `T.wide_pairs@36` | 小模型和临时权重回归，CLI 可选。 | — |
| `arch_unified_v1.yaml` | A | 1 · `n.model:50` | 7 · `c.benchmark@196` `c.distill_unified@98` `n.model@98` `t.distill@35` `T.distill_unified@70` `T.privacy@13` `T.unified@47` | P6-1 初始档，counts 由 extend_inputs 扩展。 | 文25@13 文26@66 文29@40 |
| `arch_unified_v1_small.yaml` | A | 1 · `n.model:50` | 6 · `c.benchmark@196` `n.model@98` `t.distill@35` `T.distill_unified@29` `T.privacy@13` `T.unified@47` | P6 对照档、CPU 回归。 | 文25@12 文26@66 |
| `classic_rob_v1.yaml` | A | 1 · `e.rules:48` | 59 · `c.advisor@122` `c.audit_payoff@24` `c.bench_landlord@21` `c.bench_sampler@253` `c.bench_search@21` `c.bench_styles@47` `c.benchmark@195` `c.check_curriculum@146` `c.check_signal@158` `c.distill_search@128` `c.fit_matchup@70` `c.landlord_data@38` `c.matchup_data@40` `c.opponent_data@17` `c.paired_search@31` `c.play@71` `c.response_data@30` `c.search_arena@24` `c.search_labels@64` `c.train@116` `c.train_landlord@124` `c.tune_bids@40` `e.finish@29` `e.public_tracker@30` `n.joint@36` `n.landlord@93` `n.rocket_follow@43` `n.rocket_timing@41` `t.arena@25` `t.champion@27` `t.distill@34` `t.eval_fast@86` `T.arena@28` `T.bid_strength@72` `T.closing@24` `T.curriculum@21` `T.deadline@20` `T.farmers@122` `T.finishes@26` `T.hand_after@18` `T.hand_plan@9` `T.history_replay@21` `T.landlord@92` `T.landlord_paths@33` `T.long_league@16` `T.opponents@41` `T.privacy@29` `T.recommended@20` `T.resume@19` `T.returns@39` `T.rules@78` `T.sampling_p1@25` `T.search@59` `T.search_p2@24` `T.selfplay@17` `T.signal@49` `T.styles@28` `T.training@69` `T.unified@30` | 发布、PPO、公开状态与经典对局。best、p1_trial、p2_trial、train.bat 显式传参。 | — |
| `dz_fixed_v1.yaml` | A | 1 · `e.rules:48` | 20 · `c.advisor@704` `c.bench_sampler@253` `c.benchmark@195` `c.check_curriculum@146` `c.check_opponents@64` `c.check_signal@158` `c.play@305` `c.train@554` `e.finish@29` `t.arena@25` `t.eval_fast@101` `T.csr@58` `T.curriculum@86` `T.finishes@75` `T.long_league@132` `T.opponents@41` `T.resume@78` `T.rules@283` `T.sampling_p1@25` `T.search@153` | fixed 比赛、训练、规则边界。 | — |
| `fast2.yaml` | A | 1 · `s.deadline:116` | 2 · `c.advisor@707` `T.deadline@32` | advisor 选项，T.deadline 实测档。 | — |
| `focus3.yaml` | D | 1 · `s.deadline:116` | 5 · `c.advisor@707` `c.bench_focus@111` `c.search_recall@90` `t.selfplay@24` `T.search_focus@25` | 首攻/伙伴预算，与 t.selfplay、bench_focus 和测试绑定。 | — |
| `landlord3.yaml` | D | 1 · `s.deadline:116` | 5 · `c.advisor@452` `c.bench_paths@105` `c.bench_risk@93` `s.deadline@70` `T.landlord_paths@26` | p4_paths.sh。T.landlord_paths 读配置，不导入 bench_paths。 | 文13@18 |
| `landlord4.yaml` | D | 1 · `s.deadline:116` | 13 · `c.advisor@450` `c.bench_payoff@71` `c.bench_risk@93` `c.bench_styles@23` `c.fit_matchup@50` `c.fit_response@32` `c.matchup_champion@29` `c.search_labels@90` `s.deadline@68` `t.selfplay@24` `T.matchup@106` `T.opponent@104` `T.styles@228` | p4_risk.sh，matchup 默认与 t.selfplay 教师。fit_response 仅取同名数据列。 | 文14@65 |
| `landlord5.yaml` | D | 1 · `s.deadline:116` | 5 · `c.advisor@448` `c.bench_risk@121` `c.bench_styles@23` `s.deadline@68` `T.styles@111` | p4_styles.sh，T.styles 传临时模型。 | — |
| `landlord6.yaml` | D | 1 · `s.deadline:116` | 5 · `c.advisor@446` `c.bench_risk@121` `c.bench_styles@94` `s.deadline@68` `T.defense@90` | p4_defense.sh，T.defense 使用 uniform_belief。 | 文16@12 |
| `landlord7.yaml` | D | 1 · `s.deadline:116` | 5 · `c.advisor@444` `c.bench_payoff@71` `c.bench_styles@113` `s.deadline@64` `T.payoff@102` | p4_payoff.sh，还要配套 student.pt。 | 文17@80 |
| `landlord8.yaml` | D | 1 · `s.deadline:116` | 4 · `c.advisor@442` `c.matchup_champion@35` `s.deadline@64` `T.matchup@102` | p4_matchup.sh，还要 candidate.pt。冠军模式可改为已验收路径。 | 文18@91 |
| `local_5080.yaml` | A | 3 · `c.train:77` `c.benchmark:25` `c.train_unified:218` | 4 · `c.benchmark@194` `c.champion@131` `c.train@553` `c.train_unified@430` | train.bat:22、p1_trial.sh:42、p2_trial.sh:39、c.champion:131 传入。 | 文4@316,331 文8@103 文25@26 文29@195 文30@154 文31@352,353 |
| `standard3.yaml` | A | 1 · `s.deadline:116` | 3 · `c.advisor@707` `c.bench_search@188` `T.finishes@59` | 直接运行 advisor 或 bench_search 的默认档，T.finishes 实际使用。 | 文2@74 |

`c.bench_latency:107` 还会按 `--random-arch` 传入任意架构名。`c.train_unified:219` 的 RULE 来自 `t.distill`。`c.arena:184` 查 `t.arena.RULES`。`c.bench_search:204` 与 `c.search_arena:102` 接受运行时 profile。`none` 由 `s.deadline:100` 就地构造，`matchup-champion` 由 `c.matchup_champion.current/profile` 选出 landlord4 或 8。`landlord4–8` 的计数器均指向 `runs/p4-4/counts01/opponent.pt`，7 额外指向 `runs/p4-7/payoff01/student.pt`，8 指向 `runs/p4-8/joint01/candidate.pt`。三处当前均不存在。配置和测试仍有引用，不能据权重缺失删配置。

**cpp/ 全部 16 项均为 A**。以下按 `CMakeLists.txt` 两个 pybind11_add_module 的实际源列表以及本地 `#include` 建边。K 表示 `_ddz_cpp`，S 表示 `_ddz_search_cpp`。头文件单列直接包含者，传递包含不重复计数。

| 文件 | 编译目标 / 入度 | 直接包含头文件 / 头文件的直接使用者 |
|---|---|---|
| cards.cc | K、S | ddz_core.h |
| moves.cc | K、S | ddz_core.h |
| auction.cc | K、S | ddz_core.h |
| score.cc | K、S | ddz_core.h |
| table.cc | K、S | ddz_core.h |
| env_pool.cc | K | env_pool.h |
| bindings.cc | K | ddz_core.h、env_pool.h，定义 K |
| alphabeta.cc | S | ddz_search.h |
| batched_rollout.cc | S | ddz_search.h |
| belief_dp.cc | S | ddz_search.h |
| closing.cc | S | ddz_search.h |
| hand_plan.cc | S | ddz_search.h |
| search_bindings.cc | S | ddz_search.h，定义 S |
| ddz_core.h | 8 个直接包含者 | cards.cc、moves.cc、auction.cc、score.cc、table.cc、bindings.cc、ddz_search.h、env_pool.h |
| env_pool.h | 2 个直接包含者 | bindings.cc、env_pool.cc |
| ddz_search.h | 6 个直接包含者 | alphabeta.cc、batched_rollout.cc、belief_dp.cc、closing.cc、hand_plan.cc、search_bindings.cc |

- `_ddz_cpp`（I=69）　`c.arena@15` `c.auction_data@13` `c.audit_auction@12` `c.audit_chain@12` `c.audit_closing@11` `c.audit_cooperation@12` `c.audit_farmers@9` `c.audit_landlord@9` `c.audit_rocket@11` `c.bench_auction@16` `c.bench_cooperation@11` `c.bench_farmers@12` `c.bench_landlord@12` `c.bench_pressure@11` `c.bench_sampler@14` `c.bench_search@13` `c.check_advisor@12` `c.check_curriculum@13` `c.check_opponents@15` `c.check_signal@13` `c.compare_finishes@11` `c.cooperation_data@13` `c.fit_cooperation@41°` `c.landlord_data@12` `c.matchup_data@9` `c.opponent_data@9` `c.paired_search@19` `c.response_data@11` `c.review_auction@11` `c.review_cooperation@12` `c.screen_rocket@17` `c.train@19` `c.train_unified@17` `e.env@8` `e.public_tracker@8` `n.rocket_follow@9` `n.rocket_timing@9` `o.encoder@9` `R.analysis@9` `R.diagnose@8` `R.search_probe@12` `s.landlord@8` `t.arena@12` `t.collector@13` `t.distill@14` `t.league@13` `T.arena@10` `T.auction_pairs@4` `T.bomb_responses@5` `T.closing@9` `T.cooperation@6` `T.evidence@4` `T.farmers@9` `T.finishes@9` `T.hand_after@7` `T.hand_plan@6` `T.holding@8` `T.landlord@7` `T.landlord_paths@7` `T.opponents@11` `T.payoff@10` `T.recommended@8` `T.rules@6` `T.sampling_p1@9` `T.search@219°` `T.styles@9` `T.training@6` `T.trick_control@9` `T.wide_pairs@5`。
- `_ddz_search_cpp`（I=25）　`c.advisor@161°` `c.arena@194°` `c.audit_closing@11` `c.bench_focus@14` `c.bench_search@13` `c.bomb_policy@11` `c.cooperation_data@346°` `c.paired_search@19` `c.recommended@144°` `c.search_arena@13` `n.plans@8°` `n.rocket@9` `R.analysis@9` `R.search_probe@12` `s.deadline@13` `s.endgame@7` `s.rollout@8` `s.sampler@8` `s.watchdog@13` `T.deadline@6` `T.defense@10` `T.hand_plan@6` `T.recommended@92°` `T.search@7` `T.search_p2@9`。

`cpp/search_bindings.cc:60,83,100,106,143,174,185,223` 暴露收尾、手牌规划、时钟、信念计算、求解和批量模拟。K 的 `bindings.cc` 暴露合法动作、打分、信念监督和环境池。当前是 CPython 3.12 的两份本地 `.so`。CMake 输出目录就是 `ddz/` 且使用 `-march=native`，在原树重建可以覆盖已验收二进制。`pyproject.toml` 的包发现只含 ddz*，根 configs、bat 与上述构建步骤需随部署另外保留。

### 1.5 C 类精确退役单与孤立测试判定

两批名单由反向边和真实入口交叉核对。六个 Python 文件均无任何其他 Python 来源（包括测试、三个 runs 辅助脚本），无脚本启动，无晋级摘要锁。其余十二项是无上游执行者的 shell 入口。**没有可随这 18 项整文件删除的孤立测试**。退出旧命令会影响重跑历史文档，因此采用先留 Git 快照、再从当前版本移除的方案。分类只覆盖本仓可观察调用，不保证外部任务或个人命令从未调用它们。

| 批 | 根目录相对路径 | 对应测试及边界 | 历史出处 |
|---|---|---|---|
| 1 | `ddz/cli/bench_paths.py` | T.landlord_paths 只需搜索实现与 landlord3。 | 文13@86 |
| 1 | `tools/p1_trial.sh` | 无对应脚本测试。保留其调用的底层入口与配置。 | 文4@259,262,263 文32@76 |
| 1 | `tools/p2_trial.sh` | 无对应脚本测试。保留其调用的底层入口与配置。 | 文8@80 文32@78 |
| 1 | `tools/p4_paths.sh` | 无对应脚本测试。保留其调用的底层入口与配置。 | 文13@6,9 文14@5 |
| 2 | `ddz/cli/bench_payoff.py` | T.payoff 测 fit_payoff、audit_payoff 及搜索实现。 | 文17@91 |
| 2 | `ddz/cli/bench_risk.py` | T.defense、T.styles、T.opponent 均不导入。P4-6:90 的 fit_response 读取旧 cases.jsonl，保留历史生成方法。 | 文14@34,72,73 文15@41,79 文16@91 |
| 2 | `ddz/cli/fit_opponent.py` | T.opponent 不调用训练入口。与 opponent_data 通过 data.json、编号 .pt 交接。 | 文14@11,71 |
| 2 | `ddz/cli/fit_preference.py` | T.cooperation 在函数内直接导入 t.preference，须留后者。 | 无精确路径命中 |
| 2 | `ddz/cli/opponent_data.py` | T.opponent 直接测模型和搜索。应与 fit_opponent 同批归档。 | 文14@9,70 |
| 2 | `tools/landlord.sh` | 无对应脚本测试。保留其调用的底层入口与配置。 | 文9@13 文10@10,13 |
| 2 | `tools/p4_defense.sh` | 无对应脚本测试。保留其调用的底层入口与配置。 | 文16@7,96 |
| 2 | `tools/p4_landlord.sh` | 无对应脚本测试。保留其调用的底层入口与配置。 | 文12@24,25,26,27,29 |
| 2 | `tools/p4_matchup.sh` | 无对应脚本测试。保留其调用的底层入口与配置。 | 文18@10 |
| 2 | `tools/p4_matchup_champion.sh` | 无对应脚本测试。保留其调用的底层入口与配置。 | 文18@9 |
| 2 | `tools/p4_payoff.sh` | 无对应脚本测试。保留其调用的底层入口与配置。 | 文17@7,10 |
| 2 | `tools/p4_risk.sh` | 无对应脚本测试。保留其调用的底层入口与配置。 | 文14@5 文15@5 文16@8 文17@8 文18@11 |
| 2 | `tools/p4_styles.sh` | 无对应脚本测试。保留其调用的底层入口与配置。 | 文15@5 |
| 2 | `tools/team.sh` | 无对应脚本测试。保留其调用的底层入口与配置。 | 文9@10,13,67 文12@28 文19@8,55 文24@75 |

以下三组容易被误归到 C。`T.bomb_responses` 同时覆盖 audit_chain 标签、计划器摘要、guard、重新加载与合法动作，不能仅按专用头归档。`T.bid_strength` 最接近单功能测试，但 `n.auction:42` 可构造该头，checkpoint 仍导出相应标志，且文件受晋级锁保护。`T.policy_refinement` 同时测 tune_bids 和 P6 依赖的 distill_search。将来若另行退役可选 schema，先拆出共用断言，再在冻结旧版本中保全历史回归。另一个例子是 `test_cooperation.py::test_preference_updates_only_farmer`，只有该节点对 t.preference 的引用会随偏好训练退役而孤立，其他七个函数仍保护采样、隐私与重排。

### 1.6 D 类如何合并

| 工作组 | 代码级重合与建议 | 合并验收 |
|---|---|---|
| 角色消融 | `bench_farmers` 与 `bench_cooperation` 直接复用 `bench_landlord.paired_games/public_rows/summarize`。将公共桌生成与分组下沉到 eval，保留角色替换回调。`bench_pressure.initial_stake` 单独提取 | 固定前缀下席位、首分歧与原分完全一致。保留 bench_landlord 的旧导入门面 |
| 回放审计 | `review_auction` 已复用 `review_cooperation.replay`，`audit_closing`、`cooperation_data` 均取 `response_data.results`。统一校验分片摘要、行数、种子和重放，audit_farmers / audit_landlord 分别提供角色断言 | 保留 auction 同时加倍、合作分叉与收尾证书各自规则，拒绝重复种子和缺表 |
| 专项拟合 | `fit_auction`、`fit_cooperation`、`fit_preference` 共享 `t.paired_data`，`combine_team` 顶层取前两者 restore。先拆纯恢复，再收敛数据校验。`fit_matchup` 与 `fit_payoff` 还共享 response.features、stake、actor_key | 区分输出 schema、私牌监督和部署输入，旧包严格加载，原合法动作顺序与 logits 一致 |
| 搜索插件 | `deadline` 把所有 profile 绑定在顶层，`rollout` 另导入 styles。按 profile 延迟构造旧分支，保留 BOMBS、公共候选、采样与 watchdog 基础接口。检查 spawn 子进程重导入 | 先封存全部摘要，未来版本单独验原生 adaptive3 与旧模式。配置 profile_hash、超时退回、无弃批、输出一致都要复核 |
| 训练、发布与 CLI | `t.distill` 反向导入三个 CLI，`recommended` 为两个通用符号加载 champion。将 positions/replay/paired_gaps/confirmed、RULE 和原子 JSON 写入提到可独立导入的库，保留原命令壳。把 check_signal/check_curriculum 与 bench_sampler 的统计和计时分别抽取 | 保护 `train.bat`、旧参数名与快照。`compare_arena._protocol` 比较源码与环境摘要，跨版本重新建立配对，不能放宽校验 |
| 检查点与配置 | `Model`、`save_policy_only`、`arena.load_policy` 与军师的加载策略分散。`bots.py:220–232` 也会按外部 arch 参数构造普通网络并宽松加载。以 schema 为键整理严格加载，给旧参数加兼容适配；统一 arch、rule、profile 选项来源 | 旧权重按原 schema 恢复。未知 schema、缺键、编码/规则错、摘要错必须拒绝，保持推荐失败时可控回退 |

## 2. 根目录文档整理

清仓前根目录共 **32 份 Markdown**，其中 Git 已跟踪 30 份。目标集合为 **30 份**，包括 P0 / P1 / P2 / P3 / P4 / P5 / P6 各 1、1、4、3、8、5、5 份，共 27 份，另有 2 份 17cards 与 1 份 WSL。`README.md`、`SPEC.md` 留根，本审计也留根。当前没有根目录 P6-4 报告，实物在 `runs/p6-4/{RESULTS.md,4h/RESULTS.md,promotion/REPORT.md}`，不要移动证据来补号。

- 计划最终将 27 份 P 文档同层放入 `docs/milestones/`，文件名不变，结果与计划分栏，P6-5 标为施工建议。未跟踪的 P6-3、P6-5 先纳入经审核的工作树快照，验收期间保持原位。两份旧评审和一份 WSL 方案放入 `docs/archive/`。
- 扫描 Markdown 内联链接与图片，跳过带 `://` 的外链。601 处相对目标中 217 处在本机存在，**384 处已失效**（323 处 runs、61 处 artifacts，按出现次数计）。另有两个 sandbox 绝对地址。迁移会改变 568 处相对路径的写法，33 处同层或留根目标不用改。失效的本地结果应保留原始实验 ID，标明“未随仓分发 / 本机已缺失”，可改为行内路径并附归档索引。不要把缺失报告重定向到另一场比赛。
- 下表按当前行号列需改的**目标前缀**，同一行同一类合并。`../../runs` 代表把原 `runs/...` 变为 `../../runs/...`，文件名和 fragment 保持。计数含同层链接，不含纯文本反引号和 sandbox 地址。若先只移部分文件，按实际源和目标的新位置重算相对路径。

| 文号与文件 | 目标 | 存在 / 缺失 | 需调整的目标及原行号 |
|---|---|---|---|
| 文1 `17cards-advice.md` | archive | 0 / 0 | L379–380 两个 sandbox 绝对地址，另修 |
| 文2 `17cards-review.md` | archive | 0 / 0 | — |
| 文3 `P0-RESULTS.md` | milestones | 1 / 0 | `../../SPEC.md`@66 |
| 文4 `P1-RESULTS.md` | milestones | 8 / 44 | `../../artifacts`@7,69,86,110,239,349,353,354,355,356,357,358,359 · `../../runs`@24,38,44,50,51,92,120,130,149,192,196,207,210,215,217,221,268,272,349 · `../../ddz`@28,116,179 · `../../SPEC.md`@88 · `../../tests`@118 · `../../tools`@259 |
| 文5 `P2-5-FOCUS.md` | milestones | 0 / 4 | `../../artifacts`@68 |
| 文6 `P2-5-RESULTS.md` | milestones | 1 / 9 | `../../artifacts`@19,30,58,73,87,102,129 |
| 文7 `P2-6-RESULTS.md` | milestones | 4 / 15 | `../../runs`@9,10,11,12,49,83 · `../../artifacts`@51 · `../../ddz`@83 · `../../tests`@83 |
| 文8 `P2-RESULTS.md` | milestones | 10 / 11 | `../../runs`@5,110,112 · `../../ddz`@13,14,18,36 · `../../SPEC.md`@18 · `../../tests`@18 · `../../artifacts`@111,113 |
| 文9 `P3-FARMERS.md` | milestones | 7 / 10 | `../../runs`@7,71,75 · `../../artifacts`@26,54,58,67 · `../../ddz`@71,73 |
| 文10 `P3-LANDLORD.md` | milestones | 5 / 8 | `../../runs`@13,84,85,105 · `../../artifacts`@51,74 · `../../ddz`@80,81,82,83 |
| 文11 `P3-PILOT.md` | milestones | 3 / 12 | `../../artifacts`@3,11,36,48,61,65,78 · `../../ddz`@40,52 · `../../runs`@65 |
| 文12 `P4-2-LANDLORD.md` | milestones | 2 / 12 | `../../runs`@3,12,39,40,42,46,48,54,63,65 · `../../ddz`@12,14 |
| 文13 `P4-3-PATHS.md` | milestones | 3 / 15 | `../../runs`@3,26,39,43,45,49,57,61,63,64,65,67,77 · `../../ddz`@13,15 · `../../configs`@18 |
| 文14 `P4-4-OPPONENT.md` | milestones | 7 / 11 | `../../runs`@5,16,36,49,51,57,59,61 · `../../ddz`@9,10,11,28,34 · `../../configs`@65 |
| 文15 `P4-5-STYLES.md` | milestones | 5 / 16 | `../../runs`@5,33,34,35,36,37,45,47,49,53,64,68,70 · `../../ddz`@13,15,25,41 |
| 文16 `P4-6-DEFENSE.md` | milestones | 6 / 15 | `../../configs`@12 · `../../runs`@12,24,32,36,51,57,59,61,65,75,79,81 · `../../ddz`@16,18,20,24 · `../../tests`@61 |
| 文17 `P4-7-PAYOFF.md` | milestones | 8 / 17 | `../../tools`@10 · `../../runs`@10,25,31,35,39,41,52,63,72,74,76 · `../../ddz`@16,25,29,31,33 · `../../tests`@76 · `../../configs`@80 |
| 文18 `P4-8-MATCHUP.md` | milestones | 8 / 16 | `../../runs`@5,18,27,29,39,40,44,59,68,70,72,91 · `../../ddz`@16,29,33,35,39,57 · `../../tests`@72 · `../../configs`@91 |
| 文19 `P4-JOINT.md` | milestones | 4 / 13 | `../../runs`@3,15,19,20,33,64,89 · `../../ddz`@64,66,68 · `../../tests`@89 |
| 文20 `P5-2-COOPERATION.md` | milestones | 5 / 38 | `../../advisor.bat`@7 · `../../runs`@22,26,32,33,34,35,36,38,40,42,46,50,51,52,54,58,62,63,64,70,74,75,76,85,86,87,88,89,90,91 |
| 文21 `P5-3-LANDLORD.md` | milestones | 7 / 62 | `../../advisor.bat`@5 · `../../runs`@7,21,25,26,27,31,33,41,47,49,55,62,64,66,70,74,76,78,82,86,87,88,90,92,94,98,100,110,116,119,120,129,130,140,144,146,147,149,151 · `../../cpp`@15 |
| 文22 `P5-3-MIDGAME.md` | milestones | 5 / 21 | `../../runs`@3,7,13,14,16,18,19,25,26,32,48,50,52 · `../../ddz`@30,46 |
| 文23 `P5-3-ROCKET.md` | milestones | 7 / 14 | `../../runs`@3,9,20,22,35,39,40,41,42,43,44,61 · `../../ddz`@28,29,30,31,46 |
| 文24 `P5-SELFPLAY.md` | milestones | 9 / 21 | `../../advisor.bat`@3 · `../../runs`@7,11,15,23,24,26,35,89,96,98,106,107,109 · `../../ddz`@87,88,89,90 |
| 文25 `P6-0-RESULTS.md` | milestones | 8 / 0 | `../../configs`@12,13,26,39 · `../../ddz`@15,25,39 · `../../tests`@38 |
| 文26 `P6-1-RESULTS.md` | milestones | 8 / 0 | `../../ddz`@55,69,73,79,83 · `../../configs`@66 |
| 文27 `P6-2-RESULTS.md` | milestones | 11 / 0 | `../../ddz`@47,59 · `../../runs`@48,50,67 · `../../tests`@50 |
| 文28 `P6-3-RESULTS.md` | milestones | 26 / 0 | `../../runs`@20,34,40,42,59,83,85,89,99,123,124,126 · `../../ddz`@67,71,73,74,93,125 |
| 文29 `P6-5-PLAN.md` | milestones | 29 / 0 | `../../runs`@3,25,28,65,72,82,91,99,147,165,176,272,334,342,353,364,374,413 · `../../SPEC.md`@13 · `../../tests`@91 · `../../cpp`@289 |
| 文30 `README.md` | 根 | 2 / 0 | — |
| 文31 `SPEC.md` | 根 | 7 / 0 | `docs/milestones`@7,85,189,215,219,403 |
| 文32 `WSL-PLAN.md` | archive | 11 / 0 | `../milestones`@5,57,76,78 · `../../SPEC.md`@71 |

**关键反向链接与例外**

- `README.md:46,174` 现有可点击链接指 `SPEC.md` 与 `LICENSE`，留根不改。第 46 行 `P0-RESULTS.md`、`P5-SELFPLAY.md` 只是反引号文字，改为指向 `docs/milestones/` 的链接。第 51–70 行附近的目录树补 docs、vision、advisor_cv.bat。第 160 行附近规划与实际进度已不一致，补充 P6-0 至 P6-3、4h 与“搜索待验收”，保留现役标注。
- `SPEC.md` 第 7 行两条 P0/P1，第 85 行 P2，第 189 行 P1，第 215 行 P2-5-RESULTS，第 219 行 P2-5-FOCUS，第 403 行 P2-6-RESULTS 全加 `docs/milestones/`。WSL-PLAN 对 P 文档改为 `../milestones/`，对 SPEC 改为 `../../SPEC.md`。其 76 行与 P2-RESULTS 第 22、75 行引用 P1 的 `#1-起点与复现边界` 或 `#7-复测方法`，对应标题仍在 P1 第 11、255 行。
- `17cards-advice.md:379–380` 的 `sandbox:/C:/...` 第一项改为同目录 `17cards-review.md`，第二项 `17cards-evidence.zip` 缺件，留说明。第 253 行 SPEC 及 `17cards-review.md` 的源码文字若链接化也要回根两层。
- P6-5 第 82 行的 protocol 与 scope 可检查路径，不改原文件。已检查本地 external 两份报告和 p6-4 三份报告对根阶段文件名的反引，未发现需要改写的直接引用。`runs/external-18def9e/search_probe.py:24` 与 REPRODUCE.md 的旧 counter120 路径已缺，复现时在隔离副本按同一 SHA 映射 release 快照。
- **C 清单上的实际链接**　P1 第 259 行指 p1_trial.sh，P4-4 第 9、11、34 行指 opponent_data、fit_opponent、bench_risk，P4-5 第 41 行指 bench_risk，P4-7 第 10 行指 p4_payoff.sh。对应批次一并改成带归档提交号的源码引用，或行内原路径加检出说明。其余复现命令按第 1.5 节的文号核对，统一标“从仓库根目录运行，需检出历史提交”，**不要**机械地给命令行参数增加 `../../`。
- 迁移作为独立提交，按此表逐项指定文件。用新源目录解析每个旧目标，对存在项逐个核实；缺件清单逐项对照，要求无新增缺失。计划或报告中提到但源码尚未提供的 `release_evidence.py`、`audit_unified.py`、`certified.py`、`seed_registry.py` 等仅为拟议路径，不计入现有文件。

## 3. 测试套件体检与拆分

共 48 个测试源文件、278 个静态 `test_*` 函数，另有一份 144 行 JSONL。参数化会展开更多用例，本文没有收集或实测 pytest。CLI 列为直接 import 的 `ddz.cli` 文件名，° 表示局部导入，其他 import 可在第 1.3 节反查 T 代号。

| 标识 | 执行边界 |
|---|---|
| 快 | 有节点进入下方快速集。文件其余部分仍须在扩展回归运行 |
| 核心+ | 规则、训练、限时、发布和评测集成，耗时与负载需单独测量 |
| 兼容 | 保留 P5 现役、旧包、回退、历史训练和复现。部分同时覆盖公共逻辑 |
| 专项 | 主要检验 P3–P5 可选路径，保留至对应功能正式移出，先拆混合断言 |
| 外部 | 需要上游代码、权重或独立运行时的节点分开调度 |

| tests/ 文件 | 函数 | 主组 | 直接 CLI | 保护内容与成本信号 |
|---|---|---|---|---|
| `test_arena.py` | 8 | 核心+ | arena、check_finishes、compare_arena | 配对记分、协议/种子、同模型对局和重放。临时权重，部分为多桌。 |
| `test_auction_pairs.py` | 3 | 兼容 | auction_data、audit_auction、bench_auction°、combine_team°、cooperation_data | P5 叫抢分叉、私牌排除、导出与重复桌。t.auction、fit_auction 关联。 |
| `test_bid_strength.py` | 3 | 专项 | combine_team | 只测可选叫抢强度、底牌枚举与导出。仍有 n.auction 分支。 |
| `test_bomb_responses.py` | 7 | 专项 | advisor、audit_chain、audit_cooperation、audit_rocket、bomb_policy、combine_team、cooperation_data、screen_rocket | 可选炸弹头、guard、火箭筛查和摘要。含 128 副采集，混有通用保护。 |
| `test_champion.py` | 6 | 兼容 | champion | 旧晋级拒绝、损坏、回退、真实导出到 tmp_path。 |
| `test_closing.py` | 19 | 核心+ | advisor、audit_chain、audit_closing、combine_team | C++ 证书、反炸、模式 0–6、导出。含 1300 次循环与批量重放，保留模式 2。 |
| `test_cooperation.py` | 8 | 兼容 | auction_data°、audit_cooperation、cooperation_data | 分叉重放、PairNet、打分与隐私，局部导入 t.preference。 |
| `test_csr.py` | 2 | 快 | — | 分段概率/熵与动作置换等变。快集取 FP64 对照。 |
| `test_curriculum.py` | 11 | 核心+ | check_curriculum、train、trial_report° | 调度、价值掩码、KL、教师和恢复。混合 P2 诊断与通用训练。 |
| `test_deadline.py` | 1 | 核心+ | — | 真实 fast2 时限和 none，自动选 CUDA。函数名含 standard3，正文未加载它。 |
| `test_defense.py` | 8 | 专项 | advisor、bench_search、fit_response | landlord6 防守、反制、fit_response 与超时，使用 uniform_belief。 |
| `test_distill_unified.py` | 4 | 快 | distill_unified | 取伙伴标签、错误教师。另有 24/12 桌采集、优化与训练头往返，转核心扩展。 |
| `test_evidence.py` | 2 | 兼容 | combine_team、cooperation_data、fit_cooperation | v3 响应证据、公开历史、无私牌往返。 |
| `test_farmers.py` | 8 | 兼容 | advisor、audit_farmers、bench_farmers、landlord_data、train_landlord | v1 农民头、提示、cover 与旧训练。不能随 P3 壳移除。 |
| `test_finishes.py` | 3 | 核心+ | check_finishes | 公开收尾、跳过搜索与回放，覆盖 standard3。 |
| `test_hand_after.py` | 1 | 核心+ | — | 剩余牌与初始评分一致性，large_v1。 |
| `test_hand_plan.py` | 2 | 核心+ | — | 原生手牌规划、保炸、非法牌，含 220 个随机手牌。 |
| `test_history_replay.py` | 1 | 核心+ | — | 流局、加倍、过牌下增量 GRU 对照。 |
| `test_holding.py` | 3 | 兼容 | combine_team、cooperation_data | v3 条件持牌、穷举质量和保存加载。 |
| `test_joint.py` | 4 | 兼容 | champion | 联合 PPO 恢复与角色门禁，另有 CUDA Graph 专项。 |
| `test_landlord.py` | 5 | 兼容 | advisor、audit_landlord、bench_landlord、landlord_data、train_landlord | 地主基类、冻结、阶段分歧与手录加载，含 128 个种子。 |
| `test_landlord_focus.py` | 6 | 专项 | bench_landlord° | P4-2 地主冻结和焦点权重，含 checkpoint 与晋级否决，仍被 learner 引入。 |
| `test_landlord_paths.py` | 10 | 专项 | advisor、bench_search | landlord3 的确认、尾部风险、残局时限。无 bench_paths 依赖。 |
| `test_live_inputs.py` | 3 | 快 | advisor | 底牌边界、纠错、提示。部分调用假缺失路径生成小网络。 |
| `test_long_league.py` | 5 | 核心+ | — | 调度、快照容量、旧档迁移、篡改防护，临时文件。 |
| `test_matchup.py` | 7 | 专项 | bench_search、fit_matchup、matchup_champion、matchup_data、search_labels | landlord8、标签选择与挑战，临时 candidate、模拟搜索。 |
| `test_opponent.py` | 8 | 专项 | bench_search | 单数。P4-4 分牌估计、8192 样本、临时模型和时限。 |
| `test_opponents.py` | 7 | 外部 | check_opponents | 复数。含本地规则、隐私和失败关闭，另有官方裁判、三家权重及可选独立进程。 |
| `test_paired_search.py` | 2 | 快 | paired_search | 现役验收分组、席位轮换与原分符号。合成记分与叫抢，未启动完整搜索。未跟踪。 |
| `test_payoff.py` | 6 | 专项 | audit_payoff、bench_search、fit_payoff、response_data | landlord7、旧 PASS/接牌教师及蒸馏，临时学生与模拟计数器。 |
| `test_policy_refinement.py` | 4 | 兼容 | bench_search、distill_search、tune_bids | 旧 tune_bids 与 P6 复用的 confirmed、只改出牌头等约束并存。 |
| `test_privacy.py` | 1 | 快 | — | 三档策略的私牌不变性，快集取 unified_v1_small。 |
| `test_recommended.py` | 6 | 兼容 | arena°、bench_cooperation、check_advisor°、combine_team、recommended | 必要门禁。临时 BASE/快照、损坏回退、收尾引擎与单桌一致性，最后一项走完整牌局。 |
| `test_resume.py` | 6 | 核心+ | train°、trial_report° | 多代恢复、随机流、KL 保护和隔离，临时 checkpoint。 |
| `test_returns.py` | 2 | 核心+ | — | 参数量、价值初值、确定回放、重发零自举。 |
| `test_rules.py` | 12 | 快 | advisor°、play° | 取支持集、计分和牌型。两个规则各 80 局压力及输入模拟放核心扩展。 |
| `test_sampling_p1.py` | 7 | 核心+ | bench_sampler | 采样压缩、GRU、随机流、填充 CSR。两处显卡条件，P6 仍用采样器。 |
| `test_search.py` | 6 | 快 | — | 取强制候选。另有信念 DP、精确求解、回放和自动选 CUDA 的 rollout。 |
| `test_search_focus.py` | 4 | 专项 | advisor、bench_search | focus3 与 adaptive3 预算、同队配合、复核回退。 |
| `test_search_p2.py` | 12 | 快 | bench_search°、search_arena° | 取配置与过期根。真实子进程、模拟重放、GRU 与 deadline 进核心扩展。 |
| `test_selfplay.py` | 6 | 兼容 | champion | P5 角色轮换、旧搜索蒸馏、归档/回滚与 deal 隔离。 |
| `test_signal.py` | 2 | 兼容 | check_signal | 旧 PPO 信号统计与冻结权重回放，临时生成。 |
| `test_styles.py` | 10 | 专项 | advisor、bench_search | landlord5 分区与风格、对抗，含 CPU/CUDA 参数分支。 |
| `test_training.py` | 4 | 核心+ | — | EnvPool、PPO、CSR 与 GRU 前后向，部分自动选 CUDA。 |
| `test_trick_control.py` | 9 | 兼容 | advisor、audit_cooperation、bench_cooperation、bench_pressure、bench_search、combine_team、cooperation_data、fit_cooperation、inspect_pairs、review_cooperation | 地主控制、重夺与压力、策略往返及配对干预。含批量收集。 |
| `test_unified.py` | 10 | 快 | bench_latency、train_unified | 取座位、种子与 KL。另有大档导出、144 局面、配套 critic、恢复与两项外部对手。 |
| `test_vision.py` | 9 | 快 | — | 取手动暂停与图像模板。合成图和状态机全保留，单独隔离本地录像。 |
| `test_wide_pairs.py` | 5 | 兼容 | audit_cooperation、combine_team、cooperation_data、inspect_pairs | 宽候选、同副不可拆分、隐私与导出，含旧扩展宽度。 |

### 3.1 外部资产、慢路径与覆盖缺口

- `test_opponents.py:112–167` 的 `test_official_referee_matches_full_deals_and_ambiguous_planes` 需要 pinned DouZero 代码。`test_external_adapters_batched_and_replay` 按三家参数化，需要真实权重，PerfectDou 另需 Linux 与 `third_party/perfect-py37/bin/python3.7`。`test_unified.py:132,227` 标记的两个 PPO 外部用例都构造 ADP；仅探测 DouZero 目录不能保证 ADP 权重完整。
- `test_vision.py:7,18,170` 缺 cv2 时整文件跳过，缺 `cv/12月26日 (1).mp4` 时跳过 `test_dec26_video_end_to_end`。当前视频存在。模板和脚本交付、手录、视觉合成断言必须单独验，录像再单列。`test_unified.py:97` 和 `bench_latency.py:93` 共用 `tests/fixtures/latency_classic_rob_v1.jsonl`。单测只回放局面，不能代替 GPU 搜索延迟验收。
- `test_joint:129`、`test_sampling_p1:47,169`、`test_styles:61` 有 CUDA 专项或参数。`test_deadline:15`、`test_search:241`、`test_training:38,105` 会自动选设备。子进程、环境池、穷举、恢复、多桌与本地视频均应与快速集隔离。对外部资源的 skip 单独列账，缺资源不能记成实测通过。
- 未查到测试必须读取生产 `runs/*.pt`。特别是 `test_recommended` 用临时目录和模拟摘要，`test_trick_control` 的“真实”检查点也是临时构造。必须另补第 5 节的五份 P5 严格加载和两份 P6 加载检查。另加真实选中版本、坏 active/缺键、P6→P5 回退的隔离副本测试，禁止破坏生产原件模拟故障。

### 3.2 快速核心回归，目标小于 10 秒

先按精确 node ID 分组，无需先修改 pytest 配置。以下命令只供后续空闲窗口使用，从仓库根目录在同一 Bash 会话定义，禁用显卡、插件自动加载、字节码和 pytest 缓存。使用已装好项目、OpenCV 与两份匹配扩展的 3.12 环境。避免通过 `-m` 先收集整个仓库。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=/root/.venvs/ddz/bin/python
fast_nodes=(
  tests/test_rules.py::test_support_85_bins_exact
  tests/test_rules.py::test_worked_scoring_example_spec_1_2
  tests/test_rules.py::test_move_generation_edge_cases
  tests/test_csr.py::test_csr_log_softmax_and_entropy_match_dense_fp64
  tests/test_search.py::test_mandatory_candidate_recall
  tests/test_search_p2.py::test_profile_knobs_and_validation
  tests/test_search_p2.py::test_expired_and_nonfinite_root_returns_legal_action
  tests/test_live_inputs.py::test_public_bottom_cannot_move_to_other_farmer_or_disappear
  tests/test_distill_unified.py::test_partner_labels_require_matching_seat_and_deal
  tests/test_distill_unified.py::test_search_rejects_different_teacher
  tests/test_unified.py::test_ppo_rotation_and_seed_partition
  tests/test_unified.py::test_cold_reference_cache_and_kl_direction
  tests/test_paired_search.py
  'tests/test_privacy.py::test_actor_and_belief_invariant_to_unknown_card_reassignment[unified_v1_small]'
  tests/test_vision.py::test_manual_fix_pauses_before_old_frame_can_be_applied
  tests/test_vision.py::test_action_masks_and_alignment
)
ddz_fast_regression() {
  "$PY" -B -c 'import cv2'
  time "$PY" -B -m pytest -p no:cacheprovider -o addopts= -q --durations=8 "${fast_nodes[@]}"
}
```

目标按单进程 pytest 墙钟计，包含导入、收集与临时目录成本。后续在无并行任务时先记冷启动，再测 3 次热启动，分别报告最慢时间、skip 与慢节点。若超时先把耗时的模型初始化移入核心扩展，保留规则、CSR、合法动作、P6 标签、配对记分和视觉底线。**10 秒是目标，当前没有实测保证。**

### 3.3 历史兼容与非快速核心

历史兼容与专项合计 24 个文件，未来使用下列明确清单。现役时改加载与收尾，必须先跑相关兼容测试；跨代改动再跑整组。其余 24 个文件构成核心扩展与外部集，快速节点可以重复。资源齐备时再运行对应的外部和硬件用例，计划不以跳过硬件用例判定 GPU 发布通过。

```bash
history_files=(
  tests/test_auction_pairs.py
  tests/test_bid_strength.py
  tests/test_bomb_responses.py
  tests/test_champion.py
  tests/test_cooperation.py
  tests/test_defense.py
  tests/test_evidence.py
  tests/test_farmers.py
  tests/test_holding.py
  tests/test_joint.py
  tests/test_landlord.py
  tests/test_landlord_focus.py
  tests/test_landlord_paths.py
  tests/test_matchup.py
  tests/test_opponent.py
  tests/test_payoff.py
  tests/test_policy_refinement.py
  tests/test_recommended.py
  tests/test_search_focus.py
  tests/test_selfplay.py
  tests/test_signal.py
  tests/test_styles.py
  tests/test_trick_control.py
  tests/test_wide_pairs.py
)
ddz_history_regression() {
  "$PY" -B -m pytest -p no:cacheprovider -o addopts= -q -rs --durations=12 "${history_files[@]}"
}
```

## 4. runs/ 磁盘与资产留存

### 4.1 本机实物

共 8 个一级目录。排除整棵正在写入的 `runs/p6-4/promotion/search/` 后，按文件元数据合计 **547 个普通文件，3,511,069,006 字节（3.27 GiB）**，按逻辑长度计，未读取大文件内容。`df -h .` 显示所在 Windows 卷约 1.9 T、可用 925 G，卷总占用包含仓库以外数据。以下按互斥范围统计，单位 MiB，未把运行中子树或 third_party、cv 计入。留存列为治理建议，不表示文件已设置权限。

| runs/ 下相对路径 | 文件 | MiB | 留存 | 边界与依据 |
|---|---|---|---|---|
| `external-18def9e` | 60 | 307.78 | 永久只读 | 18def9e 基准。保留 protocol、seeds、三家两协议与 transfer 两组牌谱、stages、探针、诊断源码和复现说明。 |
| `p5-2/release` | 12 | 94.01 | 永久只读 | 整个 v1 发布库（含隐藏锁、active、5 对 pt/json）。留原目录与回退历史，不做去重。 |
| `p5-2/p5-139533` | 11 | 374.83 | 永久只读 | BASE、P6 冻结对手。保留 policy_latest、ckpt_latest、source.json、两组历史验证。 |
| `p5-4/p5-157241` | 2 | 324.67 | 永久只读 | P6 第二档旧冠军。保留 policy_latest.pt、ckpt_latest.pt。 |
| `p5-4/transfer` | 6 | 21.47 | 永久只读 | 外测对照、迁移说明、验收与 CPU/CUDA 记录。 |
| `p6-0` | 10 | 0.06 | 保留小样本 | 早期吞吐与三档延迟、测试记录，体积很小。晋级后可整体离线。 |
| `p6-1/labels` | 2 | 0.08 | 永久只读 | search.json 与 search.jsonl 绑定教师与 profile，P6-3 复现和 P6-5 参考。 |
| `p6-1/pair` | 7 | 56.14 | 永久只读 | 大档是 refine 起点，保留两档 policy + critic、训练计划与指标。 |
| `p6-1/eval` | 86 | 219.90 | 可封存 | 冷启动与 P6-2 的配对对照。在回放归档核准后将重复本机副本转冷。 |
| `p6-1/latency` | 4 | 0.04 | 保留 | 两档延迟对照。 |
| `p6-2/main` | 5 | 180.52 | 条件回收 | 保留 policy.pt、metrics、summary、plan。仅 resume.pt 可在放弃原地续训且异盘验档后下线。 |
| `p6-2/eval` | 37 | 73.41 | 可封存 | 六小时版对照。保留配对数据、协议、分组顺序。 |
| `p6-2/latency` | 2 | 0.02 | 保留 | 历史延迟对照。 |
| `p6-3/cold` | 6 | 47.19 | 永久只读 | 包含 unified_v1/{policy,critic}.pt，P6-4 默认起点与参考。保留指标、计划、审计与日志。 |
| `p6-3/no-close.pt` | 1 | 21.46 | 可封存 | 关闭收尾消融。若转冷需保持张量身份与分支配置。 |
| `p6-3/rl` | 11 | 184.96 | 条件回收 | 止损的一小时 PPO，保留 policy、漂移、统计、曲线和复现参数。仅 resume.pt 作为候选。 |
| `p6-3/eval` | 79 | 262.89 | 永久只读 | 保留完整冷启动配对对照及同牌切片证据，与 P6-4 闸门有关。 |
| `p6-3/latency` | 2 | 0.02 | 保留 | 144 局面冷启动测时。 |
| `p6-4/rl` | 9 | 185.76 | 永久只读 | 4h 的一小时父本。parent.checkpoint、plan、metrics、policy 均关联，不可覆盖。 |
| `p6-4/eval` | 28 | 56.12 | 永久只读 | 一小时闸门与 4h 的成对对照。 |
| `p6-4/4h` | 89 | 374.46 | 永久只读 | 候选与续训父本。保留 rl 五件套、漂移和验证、eval、one-hour-tail、latency、monitor、报告及测试记录。 |
| `p6-4/smoke` | 4 | 0.16 | 可封存 | 烟测只有诊断、参考、指标、计划，1h 报告有链接，建议保留。 |
| `p6-4/promotion` | 61 | 562.39 | 封存后永久只读 | 统计仅含静态根文件、pilot 与 pure。保留 REPORT、analysis.py、协议、牌号、12 组盲测原始牌谱、复核记录和 paired.json。 |
| 其余阶段根文件 | 13 | 0.08 | 保留 | p6-1/2/3/4 的测试与训练日志、exposure.json、gate.json、RESULTS.md 等。 |
| `p6-4/promotion/search` | — | 不计 | 写入中，完全禁碰 | 不统计增量，不做压缩、同步或清理。结束后连同协议、scope、日志、原始记录、验收结论与校验清单永久封存。 |

### 4.2 身份与不可替换的配对关系

下表为 active 和发布旁证、`runs/p6-4/4h/rl/{plan,summary}.json`、外测与晋级协议所记的期望值。本次未重新散列大权重。后续“资产守卫”应核实实际字节。前缀供人读和启动器展示核对，自动校验资产身份时一律比较完整值。

| 对象 | 记录的 SHA-256 |
|---|---|
| P5-3 v3 现役 | `e2d14a336250e8c64fde35579b6eb21d54f1b31e0c0ab0a23587c9c778d2ced4` |
| 上一验收版 | `1536d7808dac91ca1c8325862fae8c3f59e716424c5e849216884030051e005e` |
| 再上一版 | `1be5aa9ec589780e2a9df92cb1a535768fbafe3db75806c0399a841d1a7a9505` |
| p5-139533 | `722c89daceb06950c4c528f60e77c9fde161b7b1535809a4d27335868001624c` |
| p5-157241 | `66d15d577d9d30cd133b4e13caabc27903cd3d06feab7e65e200899f41d6c048` |
| transfer | `53af08de1788c92fa0cfbcc1dba65988cd9b0ce1d285ef65d3f0a8ec761dbd58` |
| P6-3 冷启动 | `69a42e8b5aefa612ae9fa557bd8c876a0ee117ce8503c075351b95ff6f07092d` |
| 冷启动 critic 包 | `787f8295ec6aaddb782c0bbd861d80f1ad8413a163b75ad4d8c3ee9bb3c862cf` |
| P6-4 一小时策略 | `29eb9cd673c3bdba01e67b14968ac82b17c3e0606cf1531b4a4594eca0dc2176` |
| P6-4 四小时策略 | `3e8e23d1dc44709fc4242feb9563c24e80f1f4c96dc912524b6aaa2aa27b9d49` |

- `train_unified.extension_source:184–196` 对一小时父本检查计划、训练时长、日志与策略并取断点摘要。`4h/rl/plan.json` 的 `parent.checkpoint` 属于 1h。4h 自身 `resume.pt` 必须另取摘要，与 `policy.pt、plan.json、summary.json、metrics.jsonl` 一起保存。当前 `--extend-from` 只准从 1h 延至 4h，不能把 4h 目录当成 `--start` 所需的 policy/critic 对。后续续训写入全新子目录。
- `ddz/eval/assets.py` 对 `third_party/{DouZero,PerfectDou,douzero_WP,perfect-py37}` 有源码、权重和运行时约束。ADP 在 PerfectDou 子树中。`.gitignore` 排除了 runs、cv、third_party、权重与二进制，Git 标签保护不了这些实物。保留 `cv/12月26日 (1).mp4` 与识别回放文本，限制本地访问，不纳入代码仓。
- **晋级后首选回收上限**仅 `p6-2/main/resume.pt` 与 `p6-3/rl/resume.pt`，合计 286,926,486 字节（273.63 MiB 左右）。须先排除后续实验或复现依赖、异盘校验且可恢复。保留证据优先，当前没有急迫理由清除。旧 eval 的原始牌谱可做异盘只读归档，保留目录层次、摘要、原始种子及协议；若旧文档/比较程序仍读原路径，保留本机原件。两档 P5 的大 ckpt、两份 P6-4 resume、任何 release 与 promotion 均不列为回收对象。

### 4.3 以后每个实验采用的容量规则

1. 训练前登记运行 ID、父权重与代码摘要、种子范围、预计生成量和余量。建议当可用空间低于卷容量 15% 或不足下一阶段预算两倍时停止开新任务，先人工归档。阈值是建议值。
2. 训练中仅滚动保留最新可恢复档、当前策略和每个已验收里程碑。原子写入时预留新旧两份空间，成功加载验证后再淘汰上代。启用旧 train.bat 前检查其 `--archive-interval 2000`，`train.py:538–540` 会持续增加永久策略副本。
3. 结束后为每批记录相对路径、字节数、SHA-256、协议、父子依赖、重建方法与持有人。晋级资料和盲测种子永久只读且不得重复用于训练、调参或新的独立盲测。留本机热副本与不同物理介质的只读副本，抽查完整恢复后再回收临时文件。失败实验保留负结果和关键回放。
4. 只对清单内停写的指定文件回收。禁止按 mtime、代号或扩展名递归删除，禁止 `git clean -fdx`。未确认用途、上游仍引用、有锁、路径为软链接、摘要不同或缺备份时跳过该批。

## 5. 分阶段安全清仓执行路线图

**以下全是未来命令，当前不得执行。** 先结束搜索、完成复核且停写，再安排独立维护窗口。即使 C1 也不在验收过程中删除。阶段一不要求 P6 晋级。阶段二必须已经完成正式替换、稳定观察、回退演练和原证据封存。任何状态、入边或验证不符即停。不得把两批串成一次无人值守任务。

### 5.1 两批共用的准备与守卫

- 在审阅后已保存当前修改及 5 个新文件的干净维护分支上操作，根以下应能找到原始只读资产。禁止直接复用现在的脏工作区做清理。单独备份未跟踪内容、忽略的证据、编译环境和扩展。不要批量暂存。备份的源树应能与原协议逐项复核。
- 两批均先定义第 3 节的 Bash 环境与函数，再执行本节定义。先检查现存外部入口、计划任务和个人脚本；仅凭静态分析无法确认仓外使用情况。受退役影响的文档在第 2 节列明。先单独提交相关归档说明，注明可重跑的完整基准提交，再动源码。以下对拟删文件逐个核对原始版本，检查新导入、脚本与晋级文件锁。无关 git 变化、相关旧脚本仍被使用或基准发生变化时，先重审该批。
- 阶段一核验 P5 推荐；阶段二按**实际获准的 P6 完整 SHA**检查选中者。已冻结的 v1 文件保持原位，不能拿“自动回到了 P5”冒充 P6 成功。若新版本更改了展示或加载接口，先给新接口接入等价的严格身份检查再继续。

```bash
audit_commit=273466ef56ef06442ee7109abd1d2e5a80bdcef52a412c09a14bbf61a75402b1
ddz_retirement_preflight() {
  test "$(git rev-parse --show-toplevel)" = "$PWD"
  local status_text
  status_text=$(git status --porcelain=v1 --untracked-files=all)
  test -z "$status_text"
  git ls-files --error-unmatch -- "$@" >/dev/null
  git diff --quiet "$audit_commit" -- "$@"
  "$PY" -B - "$@" <<'PY'
import ast, json, sys
from pathlib import Path
if not __debug__:
    raise SystemExit('需要启用 Python 断言，禁止 -O')
targets = set(sys.argv[1:])
assert targets and len(targets) == len(sys.argv) - 1
for t in targets:
    f = Path(t)
    assert f.is_file() and not f.is_symlink() and f.resolve() == Path.cwd() / t
    assert f.parent in (Path("ddz/cli"), Path("tools"))
for run in ("pure", "pilot", "search"):
    p = Path("runs/p6-4/promotion", run, "protocol.json")
    assert not targets.intersection(json.loads(p.read_text())["code"])
files = [f for root in ("ddz", "tests", "tools", "configs")
         for f in Path(root).rglob("*") if f.suffix in {".py", ".sh", ".ps1", ".yaml"}]
files += list(Path(".").glob("*.bat")) + [Path("pyproject.toml"), Path("CMakeLists.txt")]
files += list(Path("runs/external-18def9e").glob("*.py"))
files += list(Path("runs/p6-4/promotion").glob("*.py"))
mods = {Path(t).stem for t in targets if t.endswith(".py")}
for f in files:
    if str(f) in targets:
        continue
    text = f.read_text(encoding="utf-8")
    for t in targets:
        assert t not in text and Path(t).name not in text, (f, t)
    for name in mods:
        assert "ddz.cli." + name not in text, (f, name)
    if f.suffix == ".py":
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and node.module in ("ddz.cli", "cli", None):
                assert not mods.intersection(a.name for a in node.names), f
PY
  git rm -n -- "$@"
}
```

**资产守卫**只在未来空闲窗口做 CPU 严格加载，对固定的一处公开前缀检查输出维数、有限性与贪心选择。比较两次控制台输出时，包括各包的首选索引，出现任何差异先保留现场。它不训练、不启动整局搜索、不发布。原生 扩展、v1 清单与历史权重均按原身份校验。

```bash
ddz_asset_guard() {
  "$PY" -B - <<'PY'
import hashlib, json
from pathlib import Path
import torch
from ddz import _ddz_cpp, _ddz_search_cpp
from ddz.cli.bench_latency import public_positions
from ddz.obs.encoder import Encoder
from ddz.train.arena import load_policy
from ddz.train.distill import initialize
from ddz.search.deadline import load_search_profile
from ddz.cli.vision import run_vision
from ddz.vision.reader import TableReader
if not __debug__:
    raise SystemExit('需要启用 Python 断言，禁止 -O')
torch.set_num_threads(1)
def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
home = Path("runs/p5-2/release")
active = home / "active.json"
assert digest(active) == "26f37e52c68b02ce8e337e26fd92b35d25dd9c95f27b845a8da73eb8785f683c"
assert digest(_ddz_cpp.__file__) == "f21ad7c57b7f254e9b07ec66f87a6e4329bcec586bfa3e4180ebd9105dc6803f"
assert digest(_ddz_search_cpp.__file__) == "84867b89738c5419ef720edccb574df26d393bd2c9bc3aff319b88d9612cb01e"
assert load_search_profile("adaptive3").hard_deadline_ms == 3000
for f in ("capture.ps1", "glyphs.png"):
    assert Path("ddz/vision", f).stat().st_size > 0
TableReader()
manifest = json.loads(active.read_text())
items = [(home / (k + ".pt"), k, "ddz_team_v3", 139533) for k in manifest["policies"]]
cold = Path("runs/p6-3/cold/unified_v1")
assert digest(cold / "critic.pt") == "787f8295ec6aaddb782c0bbd861d80f1ad8413a163b75ad4d8c3ee9bb3c862cf"
initialize(cold)
items += [
    (Path("runs/p5-2/p5-139533/policy_latest.pt"), "722c89daceb06950c4c528f60e77c9fde161b7b1535809a4d27335868001624c", "ddz_team_v1", 139533),
    (Path("runs/p5-4/p5-157241/policy_latest.pt"), "66d15d577d9d30cd133b4e13caabc27903cd3d06feab7e65e200899f41d6c048", "ddz_team_v1", 157241),
    (cold / "policy.pt", "69a42e8b5aefa612ae9fa557bd8c876a0ee117ce8503c075351b95ff6f07092d", "ddz_policy_v1.2", 1628),
    (Path("runs/p6-4/4h/rl/policy.pt"), "3e8e23d1dc44709fc4242feb9563c24e80f1f4c96dc912524b6aaa2aa27b9d49", "ddz_policy_v1.2", 7471),
]
view, legal = next(public_positions(Path("tests/fixtures/latency_classic_rob_v1.jsonl")))
enc = Encoder()
obs, csr = enc.actor([view]), enc.actions([legal])
for path, sha, schema, gen in items:
    policy, meta = load_policy(path, torch.device("cpu"), expected_sha256=sha)
    assert (meta["schema"], meta["generation"], meta["trained_rule"]) == (schema, gen, "classic_rob_v1")
    if schema.startswith("ddz_team"):
        assert policy.cover == "off" and policy.cfg.arch_profile == "large_v1"
    else:
        assert policy.cfg.arch_profile == "unified_v1" and policy.cfg.play_head == "hand_after_unified_counts"
        assert not hasattr(policy, "partner_head") and not hasattr(policy, "critic_head")
    if sha == manifest["policies"][0]:
        assert policy.certified_close and policy.recapture and policy.landlord_chain == 2
        assert policy.pair is not None and policy.landlord_pair.control is not None
    with torch.inference_mode():
        logits = policy.act_logits(obs, csr)
        assert logits.numel() == len(legal) and torch.isfinite(logits).all()
        print(sha, schema, gen, int(logits.argmax()))
PY
}
ddz_default_guard() {
  local shown
  test "${#1}" -eq 64
  shown=$(env -u DDZ_CHECKPOINT DDZ_PYTHON="$PY" bash tools/best.sh --check-model --device cpu --search-profile none)
  printf '%s\n' "$shown"
  grep -F -- "${1:0:10}" <<<"$shown"
}
```

`ddz_default_guard` 只确认启动器显示了预期摘要前缀，完整身份由严格加载和发布清单保证。阶段二还必须核对新推荐器实际返回对象的完整 SHA、版本和降级状态，不能只看标签。原协议的引擎字节若已合法升级，在冻结环境跑旧版守卫，新版本另以获准摘要验收，禁止把当前读到的值自动写为期望值。

### 5.2 阶段一　P6 上位前可独立执行

只移除 P1/P2 试验壳与 P4-3 单独评测入口。`bench_paths` 与 `p4_paths.sh` 都没有被 P5-3、P6、视觉或任何测试当作执行目标。保留 p2_search、landlord3 配置和所有底层搜索逻辑。以下先留可恢复的本地提交引用，`git rm` 只暂存列出的删除，不自动提交。

```bash
phase1=(
  ddz/cli/bench_paths.py
  tools/p1_trial.sh
  tools/p2_trial.sh
  tools/p4_paths.sh
)
p53=e2d14a336250e8c64fde35579b6eb21d54f1b31e0c0ab0a23587c9c778d2ced4
ddz_retirement_preflight "${phase1[@]}"
before1=$(ddz_asset_guard)
ddz_default_guard "$p53"
git tag "cleanup-before-1-$(git rev-parse --short HEAD)" HEAD
git rm -- "${phase1[@]}"
git diff --cached --check
git diff --cached --name-status
ddz_fast_regression
ddz_default_guard "$p53"
after1=$(ddz_asset_guard)
test "$before1" = "$after1"
printf '%s\n' "$after1"
"$PY" -B -m pytest -p no:cacheprovider -o addopts= -q -rs \
  tests/test_recommended.py tests/test_live_inputs.py tests/test_vision.py \
  tests/test_paired_search.py tests/test_landlord_paths.py tests/test_search_p2.py \
  tests/test_resume.py tests/test_curriculum.py tests/test_sampling_p1.py
git status --short
```

验收只允许上表 4 条 D（Git 删除状态）。核对选中 P5-3 且没有回退，输入纠错、视觉、搜索超时、旧启动训练和恢复的相关断言通过。复核跳过原因后单独提交本批，保留基准标签。在 P6 仍 HOLD 时到此为止。

### 5.3 阶段二　正式切换且稳定后

前置证据包括正式晋级记录、独立的新推荐清单、准确 SHA、手录与视觉验收、3 秒搜索验收、故障切回 `e2d14a3362` 的隔离演练和可恢复备份。`P6-5-PLAN.md` 是设计稿，当前仓库尚无已验证的新发布器。上位不会消除 P6 的三份 P5 对手依赖。本批只退役剩余 14 个旧实验入口，D 的重构另开变更。

```bash
phase2=(
  ddz/cli/bench_payoff.py
  ddz/cli/bench_risk.py
  ddz/cli/fit_opponent.py
  ddz/cli/fit_preference.py
  ddz/cli/opponent_data.py
  tools/landlord.sh
  tools/p4_defense.sh
  tools/p4_landlord.sh
  tools/p4_matchup.sh
  tools/p4_matchup_champion.sh
  tools/p4_payoff.sh
  tools/p4_risk.sh
  tools/p4_styles.sh
  tools/team.sh
)
: "${DDZ_APPROVED_P6_SHA:?须由正式发布记录提供已批准的完整 P6 SHA-256}"
[[ "$DDZ_APPROVED_P6_SHA" =~ ^[0-9a-f]{64}$ ]]
ddz_retirement_preflight "${phase2[@]}"
before2=$(ddz_asset_guard)
ddz_default_guard "$DDZ_APPROVED_P6_SHA"
git tag "cleanup-before-2-$(git rev-parse --short HEAD)" HEAD
git rm -- "${phase2[@]}"
git diff --cached --check
git diff --cached --name-status
ddz_fast_regression
ddz_default_guard "$DDZ_APPROVED_P6_SHA"
after2=$(ddz_asset_guard)
test "$before2" = "$after2"
printf '%s\n' "$after2"
ddz_history_regression
"$PY" -B -m pytest -p no:cacheprovider -o addopts= -q -rs \
  tests/test_unified.py tests/test_distill_unified.py tests/test_paired_search.py \
  tests/test_arena.py tests/test_opponents.py tests/test_live_inputs.py \
  tests/test_vision.py tests/test_resume.py tests/test_search_p2.py
git status --short
```

核对 14 条删除，P6 默认身份、P5 回退、两个历史对手和两份统一策略均通过。已安装的外部资产和本机视频用例必须确实执行。另在专有验收窗口核对实际 Windows 取图、无误操作、手动补录与回退。任何涉及模型、搜索、原生扩展、配置或采样协议的未来重构需重新安排对应硬件和配对验收，以上 CPU 回归不能为其背书。

### 5.4 可选磁盘回收与回滚

源码批次不附带任何 runs 删除。若阶段二之后确需回收且已书面放弃下列两个旧实验的本机续训，先在不同物理盘做好保留原路径的只读归档并成功恢复验证，随后才可在停写窗口单独运行以下限名命令。未提供归档根、备份与原件同设备、软链接、尺寸或哈希不一致均拒绝。容量收益仅约 274 MiB，默认跳过。

```bash
: "${DDZ_VERIFIED_ARCHIVE:?先指定已恢复验证的异盘只读归档根}"
"$PY" -B - "$DDZ_VERIFIED_ARCHIVE" <<'PY'
import hashlib, sys
from pathlib import Path
if not __debug__:
    raise SystemExit('需要启用 Python 断言，禁止 -O')
root = Path.cwd()
backup = Path(sys.argv[1]).resolve(strict=True)
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
targets = {"runs/p6-2/main/resume.pt": 140114571,
           "runs/p6-3/rl/resume.pt": 146811915}
checked = []
for name, size in targets.items():
    a, b = root / name, backup / name
    assert a.resolve(strict=True) == a and b.resolve(strict=True) == b
    assert a.is_file() and b.is_file() and a.stat().st_dev != b.stat().st_dev
    assert a.stat().st_size == b.stat().st_size == size and sha(a) == sha(b)
    checked.append((a, a.stat()))
for a, old in checked:
    assert a.resolve(strict=True) == a and a.stat() == old
    a.unlink()
PY
ddz_asset_guard
ddz_default_guard "$DDZ_APPROVED_P6_SHA"
git status --short
```

**回滚路径**　若命令失败，不进入下一批。预检要求工作树干净，若本批尚未提交且未在被删路径上产生新内容，只恢复本批原文件。按失败批次二选一，恢复后重跑对应守卫。

```bash
# 阶段一失败
git restore --source=HEAD --staged --worktree -- "${phase1[@]}"
# 阶段二失败时改用下行，不能两行连跑
# git restore --source=HEAD --staged --worktree -- "${phase2[@]}"
```

已提交则单独 revert 该批提交。若磁盘回收后需恢复，将异盘两份原件按同名路径复制回空位置，逐字节比对，不能覆盖新断点。Git 不跟踪 runs，必须单独查验。发布回退仅走受控推荐流程，任何清仓命令都不得改 active、调整候选顺序、覆盖视觉资源或把 157241 换成 transfer。
