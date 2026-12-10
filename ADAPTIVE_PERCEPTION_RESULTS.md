# GAPH v3 实施与评测

V3 的交付单位是完整的操作感知模块。工程验收覆盖统一几何请求与状态、按需匹配和主动观测、L1 冻结程序复用、L2 在线程序合成、候选预检及执行反馈。打蛋器属于抓取恢复和视觉验证用例。插试管布局另用于验证同一接口的通用几何请求。逐项证据见 [V3 验收矩阵](#oracle-与-v3-验收)。

首轮同预算 M3–M6 对照已运行，各 0/1，几何补充通过的组也未取得任务成功。扩大后的未见任务评测尚未运行。当前数据支持工程路径可用，抓取成功率与总成本的收益仍待验证。

## 四种配置的多场景配对

沿用生产 PyRUA 主 Agent、RGB RoboDojo `c3af1ac` 和原 `general_pickup` 评价器。预先选定四个已知布局。普通布局为 15（笔）和 7（充电宝），困难布局为 11（打蛋器）和 32（铲子），分别涉及空夹恢复和细长物体的方向与接触证据。每个布局用同一任务提示分别运行 `fast`、`l1`、`l2`、`full_hybrid`。提示要求先请求抓取候选，几何有缺口时再按运行时反馈补充。四个布局轮换配置执行顺序。

所有组使用 qwen3.8-flash、评测 seed 0、模型 seed 1700、温度 0、原 180 秒策略上限、最多 8 次主请求及每次 1,400 个输出 token。各组均启用同一 CPU RoMa、按需补拍和状态复用。唯一配置差异是 L1 冻结库、L2 生成入口及其工具提示。正式成功和得分取自 RoboDojo 原始 `_result.json` 中匹配布局的记录。候选归因须把通过独立校验并提交的几何证据 ID 连到被实际选中的候选。跨组接触位置或角度差单独记录为观察到的差异。同布局第一次头部 RGB 的哈希一并保留。 [预先配置](outputs/gaph-v3-four-profile-paired/protocol.json) · [布局和运行顺序](outputs/gaph-v3-four-profile-paired/design.tsv)

16 局均有原评价器记录。唯一成功局为笔的 `fast`。L1 和 L2 的程序执行数、提交字段数和直接引用程序证据的入选候选数均为 **0**。三个启用 AGP 的配置在本批的官方成功率均未提高。由于程序分支未触发，本批无法估计补出的几何一旦进入候选后会带来多少收益。各布局的初始 RGB 在四组间都存在像素差异。 [逐局原始评分路径、候选及配对位姿差](outputs/gaph-v3-four-profile-paired/summary.json)

| 配置 | 官方成功 | 相对 fast 胜/负/平 | 主请求总数 | 平均策略秒 | 平均整局秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fast` | 1/4 | — | 31 | 55.9 | 94.1 |
| `l1` | 0/4 | 0/1/3 | 29 | 53.6 | 92.3 |
| `l2` | 0/4 | 0/1/3 | 32 | 57.6 | 96.0 |
| `full_hybrid` | 0/4 | 0/1/3 | 26 | 61.4 | 100.4 |

四组共用了 118 次主请求，逐局都在原预算内。充电宝的 `l1` 和 `full_hybrid` 各发生一次端点流式超时，原评价器均记录 0 分。两局按实际结果计入，未补发请求。下表的 token 为端点返回的用量。READY 和短抬确认按候选 ID 去重，选中按实际启动预抓次数计。L1 和 L2 各三列依次为提交有效字段的程序数、引用该层证据的 READY 候选数、实际选中次数。

| 场景 | 配置 | 官方分数 | READY/选中/确认 | L1 · L2 | 主请求/失败 | SAM3/HexaShell/RoMa | 策略/整局秒 | 输入/输出 token |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 笔 (15) | `fast` | 100 | 4/1/1 | 0/0/0 · 0/0/0 | 7/0 | 12/2/0 | 47.6/85.5 | 258355/1627 |
| 笔 (15) | `l1` | 0 | 4/0/0 | 0/0/0 · 0/0/0 | 8/0 | 3/1/0 | 35.6/73.5 | 268608/1072 |
| 笔 (15) | `l2` | 0 | 4/1/0 | 0/0/0 · 0/0/0 | 8/0 | 13/3/2 | 95.9/135.1 | 313867/1784 |
| 笔 (15) | `full_hybrid` | 0 | 4/1/0 | 0/0/0 · 0/0/0 | 8/0 | 8/2/1 | 70.5/108.6 | 293458/1441 |
| 充电宝 (7) | `fast` | 0 | 1/1/0 | 0/0/0 · 0/0/0 | 8/0 | 3/1/0 | 38.4/76.6 | 279128/952 |
| 充电宝 (7) | `l1` | 0 | 1/0/0 | 0/0/0 · 0/0/0 | 5/1 | 3/1/0 | 74.5/114.3 | 97649/880 |
| 充电宝 (7) | `l2` | 0 | 1/1/0 | 0/0/0 · 0/0/0 | 8/0 | 9/1/0 | 38.1/76.6 | 291566/814 |
| 充电宝 (7) | `full_hybrid` | 0 | 0/0/0 | 0/0/0 · 0/0/0 | 2/1 | 3/1/0 | 57.3/96.6 | 19527/154 |
| 打蛋器 (11) | `fast` | 0 | 3/1/0 | 0/0/0 · 0/0/0 | 8/0 | 9/2/0 | 41.1/79.6 | 300290/1171 |
| 打蛋器 (11) | `l1` | 0 | 0/0/0 | 0/0/0 · 0/0/0 | 8/0 | 4/1/0 | 37.1/75.8 | 279429/1230 |
| 打蛋器 (11) | `l2` | 0 | 3/1/0 | 0/0/0 · 0/0/0 | 8/0 | 14/2/0 | 50.9/88.5 | 287092/2070 |
| 打蛋器 (11) | `full_hybrid` | 0 | 3/1/0 | 0/0/0 · 0/0/0 | 8/0 | 15/3/1 | 75.1/114.8 | 323323/1454 |
| 铲子 (32) | `fast` | 0 | 5/1/0 | 0/0/0 · 0/0/0 | 8/0 | 12/3/2 | 96.3/134.7 | 323729/1926 |
| 铲子 (32) | `l1` | 0 | 5/1/0 | 0/0/0 · 0/0/0 | 8/0 | 9/2/1 | 67.0/105.8 | 289794/2007 |
| 铲子 (32) | `l2` | 0 | 5/1/0 | 0/0/0 · 0/0/0 | 8/0 | 8/3/0 | 45.5/83.6 | 304667/1820 |
| 铲子 (32) | `full_hybrid` | 0 | 5/1/0 | 0/0/0 · 0/0/0 | 8/0 | 10/2/0 | 42.6/81.6 | 318728/1619 |

12 次候选选择均使用非程序证据，12 次预抓和下探均通过。11 次闭爪中有 7 次空夹。4 次短抬中只确认了 1 次。发出 8 次补拍请求，4 次得到重测结果，2 次有证据信息增益。打蛋器 `l2` 短抬后仍有持物读数，视觉身份未决。铲子 `full_hybrid` 短抬后失持，恢复请求重新测量时身份歧义。铲子 `l2` 的空夹恢复先因夹爪仍关闭而拒绝，下一次调用也未匹配原失败候选 ID。全批 `NEED_GEOMETRY_PROGRAM` 返回数为 0。冻结库目前只覆盖 `region_3d` 粗区域，当前运行没有命中。 [打蛋器 L2](outputs/gaph-v3-four-profile-paired/layout-11/l2/hexashell-perception.jsonl) · [铲子 hybrid](outputs/gaph-v3-four-profile-paired/layout-32/full_hybrid/hexashell-perception.jsonl) · [铲子 L2](outputs/gaph-v3-four-profile-paired/layout-32/l2/hexashell-perception.jsonl)

真实 CPU RoMa 共调用 7 次，累计约 147.47 秒。按 `fast`、`l1`、`l2`、`full_hybrid` 的顺序分别为 2 次/41.32 秒、1 次/21.89 秒、2 次/40.91 秒、2 次/43.35 秒。L1/L2 程序执行及 L2 续接 API 调用均为 0。逐局 OpenVL 视觉工具次数、SAM3/HexaShell/RoMa 耗时、主请求等待和失败日志均进入汇总。HexaShell 测量耗时可能包含 SAM3，计算总时延时不把它们相加。 [逐局机器可读汇总](outputs/gaph-v3-four-profile-paired/summary.json)

复跑沿用原 RoboDojo 和 HexaShell 环境。以布局 15 为例，其他布局的顺序和共同提示保存在同批输出目录。

```bash
python validation/perception-loop/gaph_episode.py \
  --out outputs/gaph-v3-paired-layout15-rerun --source /path/to/RoboDojo \
  --task general_pickup --layout 15 --seed 0 --budget-s 180 --requests 8 \
  --modes fast l1 full_hybrid l2 --roma-device cpu \
  --instruction "$(cat outputs/gaph-v3-four-profile-paired/instruction-15.txt)"
```

## 空夹与短抬失持的恢复复验

逐局核对前一批的 16 份原生轨迹和实际模型轮次。7 次空夹与 1 次短抬失持均有反馈，在线几何请求为 0。具体断点如下。

| 轨迹 | 进入 AGP 前的阻塞 |
| --- | --- |
| 笔及打蛋器的空夹恢复 | 重新观测得到 `consistent_outline`，策略发出补拍请求。部分局只在第 8 次主请求执行相机移动，尚未刷新就结束。在笔的另一局中，补拍重测完成后主请求已用完。 |
| 铲子 `fast`、`l1` | 空夹后的重测返回物体疑似由高出桌面约 12–18 mm 的物体支撑。粗候选的支撑条件未通过。 |
| 铲子 `l2` | 第一次恢复查询在夹爪仍闭合时被拒绝。松爪后新查询的失败候选与实例无法匹配。 |
| 铲子 `full_hybrid` | 短抬失持，重新测量时上游回退到最近的文本匹配，运行时返回身份歧义。 |
| 打蛋器 `l2`、充电宝 `l2` | 短抬后仍有持物读数，视觉身份未决。这两局没有确认失持，未进入接触几何恢复。 |
| 冻结库 | 原库只有 `region_3d` 粗区域，接触区域或闭合方向缺口没有匹配配方。 |

[逐局诊断事件、失败候选与原始轨迹](outputs/gaph-v3-recovery-paired/prior-16-recovery-audit.json)

修正后，原实例的查询可沿用最近一次失败的候选 ID。若一个 cell 只完成松爪，运行时在返回该 cell 的反馈前完成只读恢复查询。恢复补拍刷新后直接续接原请求。替代候选可以改变接触点，或使用独立验证的轴改变夹爪闭合方向。若需要提高图程序接触点的高度避开桌面，只在同一局部区域实际有观测支持的高度范围内采样。身份、支撑、开口、IK 与碰撞仍按原生条件验证。

复跑沿用打蛋器 layout 11 与铲子 layout 32 的原任务提示、原模型、seed、CPU RoMa 和单局上限。为让 L1 能在接触恢复中参与，冻结了一份仅用于本次对照的归档主 Agent 粗轴程序。在独立的开发布局 4 和 7 中通过几何校验，布局 31 拒绝。布局 15 的开发回放有 1 个引用粗轴的候选通过预检。归档接触点图在原生预检对照中未取得可执行候选，未加入本次冻结库。试验配方只在恢复时可调用。 [复验预算和配置](outputs/gaph-v3-recovery-paired/protocol.json) · [试验配方](outputs/gaph-v3-recovery-paired/trial-registry.json) · [独立轴复核](outputs/gaph-v3-recovery-recipe-validation/axis-held-out/screen.json) · [开发轴回放](outputs/gaph-v3-recovery-recipe-validation/axis-replay/screen.json) · [接触点原生复核](outputs/gaph-v3-recovery-recipe-validation/native-replay/screen.json)

8 局都获得原 RoboDojo 评分，共发送 59 次主请求，端点失败 0 次。打蛋器 `l2` 的第三次回复只描述接下来要做的事，运行在 0 个动作步结束。其余 7 局各用满 8 次主请求。全部 8 次候选选择来自 L0，L1 和 L2 均无程序执行、几何提交或带程序证据的候选入选。全部 8 局为 0 分，两布局上前一批的四组也均为 0 分。

| 场景 | 配置 | 官方分数 | READY/选中/确认 | L1 · L2 | 主请求/失败 | SAM3/HexaShell/RoMa | 策略/整局秒 | 输入/输出 token |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 打蛋器 (11) | `fast` | 0 | 3/1/0 | 0/0/0 · 0/0/0 | 8/0 | 9/2/0 | 48.6/86.5 | 287604/2137 |
| 打蛋器 (11) | `l1` | 0 | 3/1/0 | 0/0/0 · 0/0/0 | 8/0 | 9/2/0 | 45.8/84.6 | 291010/2047 |
| 打蛋器 (11) | `l2` | 0 | 0/0/0 | 0/0/0 · 0/0/0 | 3/0 | 2/0/0 | 11.1/48.5 | 69773/240 |
| 打蛋器 (11) | `full_hybrid` | 0 | 3/1/0 | 0/0/0 · 0/0/0 | 8/0 | 18/3/0 | 64.0/102.6 | 316655/2628 |
| 铲子 (32) | `fast` | 0 | 5/1/0 | 0/0/0 · 0/0/0 | 8/0 | 12/3/0 | 48.6/87.6 | 286741/1520 |
| 铲子 (32) | `l1` | 0 | 5/1/0 | 0/0/0 · 0/0/0 | 8/0 | 18/4/0 | 54.7/93.6 | 328938/2568 |
| 铲子 (32) | `l2` | 0 | 5/1/0 | 0/0/0 · 0/0/0 | 8/0 | 17/3/0 | 57.0/94.6 | 327134/2605 |
| 铲子 (32) | `full_hybrid` | 0 | 6/2/0 | 0/0/0 · 0/0/0 | 8/0 | 11/3/0 | 59.7/97.6 | 288877/2187 |

实际复验有 5 次空夹和 1 次短抬失持。铲子 `fast` 和 `l1` 的补拍后自动续跑了原恢复请求，支撑证据仍不足。铲子 `l2` 的松爪重测把候选掩码判在机械臂或夹爪上，后续新实例不能直接沿用原失败候选。铲子 `full_hybrid` 在短抬后失持，松爪重测因身份歧义停止。打蛋器 `full_hybrid` 在第 7 次主请求发出恢复补拍请求，第 8 次回复未执行该动作。软件回归覆盖松爪续接、补拍后同请求续接、L1/L2 程序证据进入可执行候选及原生预检。最新接口回归通过 188 项。 [逐局评分、证据与时延](outputs/gaph-v3-recovery-paired/summary.json) · [铲子 L1 的同帧续跑](outputs/gaph-v3-recovery-paired/layout-32/l1/hexashell-perception.jsonl) · [铲子 L2 的重测](outputs/gaph-v3-recovery-paired/layout-32/l2/hexashell-perception.jsonl) · [打蛋器 hybrid 的恢复请求](outputs/gaph-v3-recovery-paired/layout-11/full_hybrid/hexashell-perception.jsonl)

## 抓取前主动几何调度

旧版本在有原生预检通过的候选时直接返回。前一批实际入选的候选全部带 `COARSE_HYPOTHESIS`，路径和夹爪间隙的预检通过并未使接触证据变得充分。只在空夹或短抬失持后调用 AGP，把几何程序的机会留到了目标可能已经移动或被机械臂遮挡的时候。

普通 `propose_grasps` 现在判断现有粗候选的接触证据。如果全部 READY 候选都只有粗接触依据，而最好的可观测净空余量不超过 HexaShell 估计误差的两倍，先尝试现有局部几何，再按配置请求 L1/L2。细长目标可同时请求闭合轴。门控阈值是本轮新增的调度判断，误差尚未经校准。已有候选保留为后备。输出列表为几何程序给出的不同位姿保留预检入口。

用 RoboDojo 实时 RGB 和之前主 Agent 已实际生成的归档代码做零主模型请求回放。运行器仅在普通抓取查询自动返回 `NEED_GEOMETRY_PROGRAM` 时提交归档程序。

| 布局 | 抓取前自动触发时的余量与误差 | 图程序与候选结果 |
| --- | --- | --- |
| 笔 15 | 最佳净空 3.05 mm、估计误差 2.8 mm | 验证了粗轴。建议方向由 69.4° 变为 73.5°，接近原位姿，按原候选去重规则去除。 |
| 打蛋器 11 | 最佳净空 3.06 mm、估计误差 2.5 mm | 验证了 32 个粗轮廓支持点的接触种子，候选 `0712b5006c7e394273df72c5` 携带该证据进入原生预检，精确目标仍不可达。最近解相差约 16 mm、5°，该候选未执行抓取。 |

这两个实际仿真样本证明了抓取前的自动触发，以及真实几何程序结果能进入候选预检。当前回放复用了归档程序。新版本的当场合成、选择新候选并取得官方任务成功仍待正式整局验收。专项回归通过 190 项，原专项通过 252 项。 [笔的回放](outputs/gaph-v3-pregrasp-agp/pen/oracle-results.json) · [打蛋器的回放](outputs/gaph-v3-pregrasp-agp/whisk-native/oracle-results.json) · [打蛋器原生预检事件](outputs/gaph-v3-pregrasp-agp/whisk-native/observed/hexashell-perception.jsonl)

## 软件与回归

工作区基于 `codex/perception-transfer-study` 的 `0f8a3609d7cd8a0100b1981373ebdabdf32766d9`。GAPH 接入现有 RGB RoboDojo fusion，复用了原有 OpenVL、HexaShell、RoMa、原生运动栈和 RGB 短抬验证。Legacy 配置保留。

- 原提交的 `validation/perception-loop/run_checks.py` 在独立导出的源码上通过 252 项。改动后同一入口通过 252 项。
- 扩展软件回归通过 503 项，跳过 1 项。使用工作区已有的 OpenVL 测试依赖。测试日志在 `outputs/gaph-v3-checks/focused-v3.log`。早期回归暴露出测试环境缺图像依赖和未纳入导入目标，随后补齐运行环境和测试文件选择。
- 全量收集发现 1,854 项和 5 个历史收集错误。错误文件是 `test_expansion_experiment.py`、`test_grasp_branch_prompt_v31.py`、`test_model_latency_analysis.py`、`test_transfer_analysis.py` 和 `test_transfer_experiment.py`。收集日志在 `outputs/gaph-v3-checks/full-collection.log`。历史发布文档给出了 424 项和 23 个文件，未列完整命令，499 项使用显式扩展选择。
- GAPH 专项覆盖快路径、通用字段和相对几何、共享掩码、版本失效、运行时预算、尝试越权的程序、伪造几何、三角化证据复算、真实 X5 坐标约定和候选去重。

## 冻结目标与离线 AGP

对清单 SHA-256 `d4bd8700f8eb7bf47bebb60da52dcbe006b3a0c546a51993801b9e9e1548f327` 中 18 个目标逐包核对输入哈希。6 个重测出多视角几何、10 个单视角、2 个无测量，与旧 HexaShell 回放的逐目标视角计数一致。相同输入中原自建几何有 6 个多视角、12 个单视角。固定分割候选回放中，两套几何计算的单目标中位时延分别为 89.7 ms 和 835.3 ms。计时不含在线分割、腕部移动或模型等待。

离线发现按场景分组。两份独立开发配对有足够的关联视角，独立验证有四份，来自三个场景。另有 12 个历史目标进入覆盖统计，未用于图程序准入。历史数据此前已用于开发与诊断。

使用既有 qwen3.8-flash 端点做了三轮有界发现。第一轮首稿照抄提示示例，修订调用超时，候选未采纳。第二轮两稿均因节点提交了非法参数而拒绝。第三轮由模型生成「视觉外壳 → 包围体」，读回两份开发样本的实际结果后，提交了包含点集修剪的新图。第三轮消耗 **3,086 输入、242 输出 token**，端到端耗时 69.65 秒，含 18 个冻结目标的准备。两份程序在独立验证上都通过 4/4，冻结其中一个。冻结图仅返回有观测支持的粗区域。几何误差仍需外部真值，两个轮次的模型请求也不表示抓取实验。

最终代码使用冻结库重新回放，18 个目标中 6 个进入程序发现或验证的几何准入范围，冻结程序独立验证 4/4，模型调用 0。第三轮真实程序和回放可见 `outputs/gaph-v3-remote/discovery-v3/` 与 `outputs/gaph-v3-final-replay/`。冻结库在 `validation/perception-loop/gaph-registry.json`，在线只读。

## RoMa 缓存实测

对按数字按钮场景的木质数字卡片使用带标定的头部与左腕固定输入。沿用本地权重，用 CPU 跑了同一帧对的冷、热两次匹配。冷路径运行 109.15 秒，热路径运行 0.098 秒。两次均得到 12 个待验匹配，其中 11 个通过遮挡、标定、正深度和重投影复核。已保留点的最大重投影残差为 1.12 像素。这是相机观测一致性，固定输入未提供独立物体表面误差。资料见 `outputs/gaph-v3-remote/roma-smoke.json`，使用 `gaph_discovery.py --roma-smoke cpu` 复跑。

## 主 Agent 反馈与仿真基础设施

主 PyRUA OpenAI cell 在同一份真实冻结观测上收到 `NEED_GEOMETRY_PROGRAM`，原会话继续生成了五节点图。首稿把输入传给零输入的 `outline` 节点，执行器拒绝提交，ObjectState 未接收任何输出。该探针共 4 次主 API 请求，37,727 输入和 789 输出 token，耗时 126.54 秒，真实机器人动作 0。使用更具体类型反馈的下一次冻结探针在首个模型请求达到流式截止时间，未生成图程序。首稿代码、会话事件和拒绝日志见 `outputs/gaph-v3-remote/frozen-agent-v2/`。这些记录对应真实模型在录制观测上的主会话行为。

初次正式对照在 layout 23、seed 0 的首帧之前退出。调整独立评测副本的 CUDA UUID 绑定后，Isaac Sim 又遇到同期计算进程占用显存，渲染器报告空间哈希分配失败和 Hydra 渲染错误。保留 GPU4 的实际配置及启动日志在 `outputs/gaph-v3-remote/sim-boot/`。随后在独占 GPU 上以同一 layout 和 seed 运行每组单环境配置，避免为一个 layout 一次分配十个环境。

### 单环境真实 RoboDojo 对照

`general_pickup`，layout 23，评测 seed 0。使用相同的 qwen3.8-flash、180 秒策略上限、最多 8 次主请求和原 RoboDojo evaluator。两个单环境均启动，主运行时与 GAPH 均初始化。模型在首个回复的流式截止时间内没有返回可执行的 cell，实际模型请求各 1 次，API 没有返回可计量的 token usage。两局原评价器均报 0/1 成功，均在 0 个动作步结束。此次有效抓取尝试为 0，抓取成功率、首次抓取、持续夹持和在线 L2 改善率均无可计算分母。

| 组 | 含启动的整局时间 | 主模型等待 | 真实动作数 | 实际 AGP 运行 |
| --- | ---: | ---: | ---: | ---: |
| M5 / `l2` | 159.32 s | 60.07 s | 0 | 0 |
| M3 / `fast` | 176.71 s | 60.08 s | 0 | 0 |

配置哈希为 M5 `678e0ea629cfc46390b7f5e8f1049e3c1aa59a8db4aac1938d55b54019b36ed0`、M3 `18f8743a8e11e077349c167d375b01d1cd05c8df1b8561842687befbae51db26`。日志、配置和两局的评价结果见 `outputs/gaph-v3-remote/panel-single-env/`。这一轮对照测得的是运行基础设施和端点行为。M4、M6 以及 B1 的正式配对和历史六组重跑尚未完成。

历史饼干三次接触前定位的水平偏差为 0.676、0.848 和 0.490 mm，目标峰值抬升 15.474 mm，见旧归档 `validation/hexashell/pickup-measurements.json`。这些是此前归档的对照读数，不计入新组。当前没有证据把未完成抓取归因到定位、夹爪间隙或接触控制中的单一环节。

## 复跑命令

```bash
export PYTHONPATH="/path/to/HexaShell:$PWD/source/src"
python validation/perception-loop/run_checks.py
python -m pytest -q -c source/pyproject.toml source/tests/test_gaph.py
python validation/perception-loop/gaph_discovery.py \
  --dataset outputs/transfer-study/dataset --out /tmp/gaph-frozen-replay \
  --validate-registry validation/perception-loop/gaph-registry.json

# 已启动 HexaShell SAM3，并设置 RoboDojo 与现有模型环境变量
python validation/perception-loop/gaph_episode.py \
  --out /path/to/panel --source /path/to/RoboDojo --task general_pickup \
  --layout 23 --seed 0 --budget-s 180 --requests 8 --modes l2 full_hybrid fast l1 B1
```

仿真评测入口由 RoboDojo 原有评价器打分。Oracle 使用 `validation/failure-replay/gaph_oracle.py`，仅在独立 Isaac Sim 进程内读评测真值。需要已有的 RoboDojo Python 环境，工作目录为评测副本，且配置现有 HexaShell SAM3 服务。观察组、O1 和 O2 复用同一程序与控制栈。没有独立可用的真实抓取位姿标签，因此不构造 O3。

## Oracle 与 V3 验收

O1 注入目标包围体中心并平移原有几何，保留观测尺度和方向。O2 另外替换诊断组可取得的真值长、宽、高和方向。两者仅在评测脚本中启用，其他场景物体仍使用实际观测。早期远端尝试遇到 GPU 占用、输出目录冲突和 SSH 超时。本机已完成三组隔离复跑，结果见下方诊断。

| 验收项目 | 状态 | 实际依据 |
| --- | --- | --- |
| 配置、统一观测、版本化状态 | PASS | 生产 fusion 在真实仿真中复用 OpenVL 所选掩码。重新选择同帧同一掩码时没有额外 SAM3 或 HexaShell 调用。软件回归覆盖过期主测量、错实例重测及双臂附件状态。 |
| 通用几何请求用于非抓取操作 | PASS | 真实 `insert_tubes` layout 0。L0 返回试管相对架子的位置，L1 用冻结程序补充架子的粗区域。架子状态升至 v2 后关系查询引用新版本。槽孔净空明确返回不足。见[插试管几何验收](#插试管场景的通用几何验收)。 |
| 候选状态与执行边界（软件） | PASS | 候选状态区分 `READY`、`NEEDS_NATIVE_PRECHECK`、`DIAGNOSTIC_ONLY`、`REJECTED`。专项覆盖原生预抓和下探检查通过、间隙未知、路径碰撞、机器人步数改变以及预检期间目标状态失效。 |
| 固定目标与 RoMa 复核 | PASS | 18 个冻结目标，实际 RoMa 权重的同帧对冷、热回放 |
| 同场景在线 RoMa 加载和局部几何 | PASS | 配齐依赖后，两次实际调用分别复核出 1 个和 6 个三维点。第二次形成合格的局部几何。见同场景复跑。 |
| 离线实际程序发现、修订、分组验证与冻结 | PASS | 第三轮两次实际模型调用，冻结程序 4/4 独立复跑 |
| 在线主 Agent 合成、修订并提交当前样本图程序 | PASS | 真实 RoboDojo 单局调用同一个 PyRUA 会话，记录了实际首稿、校验反馈和修订。见本机续验第二局。 |
| 真实 episode 的 L2 执行、独立校验和几何查询返回 | PASS | 本机续验的最终诊断运行执行模型生成的两步图。来自头部与左腕关联轮廓的 `region_3d` 通过校验，状态从版本 1 更新到 2，原几何查询返回 `OK`，主 Agent 继续调用抓取候选接口。 |
| AGP 几何进入候选采样（软件） | PASS | 校验后的长轴补充闭合方向，校验后的局部点集补充接触位置。测试中，原方向被拒的几何由新增方向产生了通过原生检查的候选。 |
| 空夹后按证据恢复同一实例 | PASS | layout 11 的 L2 局记录了候选空夹，打开同侧夹爪后重测原实例。补拍增加关联视角后，恢复查询以失败候选 ID 触发 `contact_center` 几何请求。Fast 上把下探失败当成空夹的调用被拒绝。 |
| 下探跟踪结束条件与阻挡判定一致 | PASS | 对上轮 L2 的下探进行无模型回放。旧逻辑在最大关节误差 0.00899 rad 时停等，末端仍落后 8.03 mm 且没有机械臂接触报告。修复保留 5 mm 原阈值，同轨迹多等待 2 个动作后误差降至 3.99 mm，`blocked` 消失。 |
| 短抬失持原因与接触恢复（回放与软件） | PASS | 按原动作回放时闭爪推移打蛋器约 8.5 mm，短抬过程中夹爪一直受闭合命令，开度仍降至 0，目标参考点最高只升约 0.53 mm。软件验证确认失持后可按原候选 ID 接入同实例几何恢复，并保持开爪、新观测与运输验证门控。 |
| 图程序接触种子、预检和有界修订（软件） | PASS | 用点集切片计算替代接触点独立校验。专项回归验证首稿被原生检查拒绝、原状态保留、同一请求修订后产生 `READY`。程序要求补拍后只有同实例实际取得信息增益才继续，仍沿用原提交配额。 |
| 在线接触恢复完成图合成与执行（打蛋器） | PASS | 短抬失持后重测并补拍同一实例，第 4 次请求得到 `contact_center` 缺口，第 5 次请求注入续接提示，第 7 次实际提交在线图。独立校验通过，产生 3 个 `READY` 候选。 |
| AGP 新候选通过预检、被选中并完成闭爪与短抬动作 | PASS | 第 8 次请求选中引用在线接触证据的 `14558a41b01d7f08f2b569c7`。同一候选的预抓、下探、闭爪、短抬均为 `OK`。 |
| AGP 新候选实际带起目标（独立回放） | PASS | 按新候选的实际动作回放，打蛋器刚体参考点升高 17.90 mm，其余 9 个刚体未随腕抬升。根据物体位姿换算的夹持附近点与手腕的末帧差约 1.70 mm。 |
| 在线身份判据修复（原动作 RGB 回放） | PASS | 旧逻辑将随腕轮廓被遮挡时的原位匹配当成静止。修复后原动作真实 RGB 回放返回 `confirmed`，头部与右腕的留出轨迹均支持目标绕夹持处转动。 |
| 原 L2 新候选通过身份验证并达到官方 10 cm 条件（独立回放） | PASS | 沿用真实 L2 曾选中的候选。修复后的 RGB 验证返回 `confirmed`，经原生预检选择可达运输路径后，目标升高 104.65 mm，原 RoboDojo 成功判据为真，100 分。 |
| 打蛋器正式 L2 局使用在线程序产生的新候选并完成任务 | FAIL | 最新同预算复跑中，`fast` 用原候选取得 100 分，L2 在空夹后的重测中缺少可信尺寸，未触发在线图。上一轮正式 L2 局选用了新候选，随后被已修复的 `wrong_object` 误判挡住。 |
| 主动补拍请求、相机动作、新帧重测 | PASS | 配齐 RoMa 后，两次腕相机移动均完成新帧重测。第二次关联视角由 2 个增至 3 个，并记录 `information_gain=True`。 |
| 同场景生成可执行抓取候选 | FAIL | 复跑中三次抓取查询均无 `READY` 或待原生预检候选。最后 64 个样本全部报 `jaw_clearance_uncertain`，最终返回 `BUDGET_EXHAUSTED`。 |
| 同场景实际闭爪和验证短抬 | BLOCKED | 候选均未进入预抓与下探。闭爪、短抬、视觉确认各 0 次。原评价器 0/1。 |
| 另一布局的候选、闭爪和实际短抬 | PASS | layout 15 的实际观测组生成 `READY` 候选，完成原生预抓、下探、闭爪和短抬。隔离评价侧测得目标抬升 27.61 mm。 |
| 另一布局短抬的视觉身份确认与任务完成 | PASS | layout 15 用绑定目标的真实短时轨迹确认随腕。状态边界修改后，固定程序再次完成预抓、下探、闭爪、试抬及确认，原评价器 100 分。此前同布局的真实 L2 主 Agent 局也达到 1/1。 |
| 同场景 O1/O2 真实瓶颈对照 | PASS | 本机独立进程重跑。O1 替换位置仍无候选；O2 替换真值包围体后，64 个样本全部超出开口。 |
| M3–M6、B0/B1 小规模同预算配对 | PASS | 同一开发诊断布局各完成一局。L1 和 L2 在对应组实际执行成功。B1 首次模型超时后按原预算重跑，观察到旧预检也拒绝了候选。 |
| M3–M6 普通和困难四布局同预算配对 | PASS | 16/16 获得原 RoboDojo 评分。每局沿用 180 秒、8 次主请求及每次 1,400 输出 token 上限，实测合计 118 次请求，无补发。逐局模型调用和耗时见[四种配置的多场景配对](#四种配置的多场景配对)。 |
| 多场景配对中验证 AGP 几何改变入选候选 | BLOCKED | 本批 L1/L2 执行、几何提交及带程序证据的入选均为 0。12 次候选选择都有记录。 |
| 多场景配对中官方成功率提高 | FAIL | `fast` 1/4，`l1`、`l2`、`full_hybrid` 各 0/4。各增强配置相对 `fast` 均为 0 胜、1 负、3 平。 |
| 空夹、短抬失持连接到同实例恢复 | PASS | 188 项专项回归覆盖松爪续接、补拍刷新后的同请求续接和 L1/L2 候选预检。铲子正式局的恢复补拍实际重新运行了原请求，返回支撑证据不足。 |
| 恢复复验中 L1/L2 新候选入选 | BLOCKED | 八局均保留原预算。恢复中仍有单视角、支撑不明、手臂遮挡和身份歧义。程序执行、完成和选中次数均为 0。 |
| 恢复复验中官方成功 | FAIL | 打蛋器、铲子两布局的四组均 0/2。逐局调用、费用代理指标及原始分数见[空夹与短抬失持的恢复复验](#空夹与短抬失持的恢复复验)。 |
| 普通抓取查询在执行前触发 AGP | PASS | 实时 RoboDojo 的笔和打蛋器，低余量且缺少独立接触证据时，普通候选查询自动返回 `NEED_GEOMETRY_PROGRAM`。 |
| 抓取前 AGP 证据进入原生候选预检 | PASS | 打蛋器的归档图通过独立校验。引用该证据的替代候选进入原生预检，结果为精确位姿不可达。 |
| 抓取前当场合成、选中程序候选并取得官方成功 | NOT_RUN | 当前回放提交归档主 Agent 程序，主模型调用 0 次。程序候选的正式整局成功仍未验收。 |
| B2 和原六组正式新配对 | NOT_RUN | 本轮使用预先选定的四个布局。B2 的历史组合还需要配套的 CoTracker3 在线权重和可比的原评测输入。 |
| 未见任务上的科研收益 | NOT_RUN | 当前覆盖四个已知布局。未运行冻结后的未见任务组。 |

`fast` 可用于检查主感知路径。研究对照使用 `full_hybrid`、`l1`、`l2` 和 `fast` 的匹配预算。当前数据不足以判定哪组改善任务成功率或减少总成本。

### 插试管场景的通用几何验收

本机使用原 RoboDojo `insert_tubes`，layout 0、评测 seed 0，启用 L0/L1/L2。通过真实的 SAM3 服务，HexaShell 在头部和左腕画面中关联试管，在头部和右腕画面中关联架子。向安装在 `robo` 上的同一 `task_geometry` 接口查询两实例。L0 返回试管中心减架子中心，世界坐标下约为 `[-246.8, -72.5, -15.3]` mm。初次关系依赖试管 v1 和架子 v1。独立校验通过的冻结程序 `region-e4855019faa9` 使用 97 个轮廓支持点补出架子的粗区域，架子状态升到 v2。再次查询依赖试管 v1 和架子 v2。粗区域携带 L1 来源和证据 ID。请求 `opening_clearance` 返回 `INSUFFICIENT_GEOMETRY` 和 `unsupported_field`。

本次生成抓取候选 0、动作 0、主模型请求及 token 0、RoMa 0、L2 触发 0。SAM3 实际调用 7 次，记录耗时合计约 0.56 秒。L1 程序执行及校验约 0.70 毫秒。这个结果只验收操作所需的查询、回退与状态追踪。插入动作与独立的槽孔精度属于未测项。[查询结果和配置](outputs/gaph-v3-task-geometry-final/task-geometry.json) · [观测及 L1 验证事件](outputs/gaph-v3-task-geometry-final/hexashell-perception.jsonl)

进一步使用生产 `build_harness` 和 `ArmToolkit` 在同一布局复跑。真实 OpenVL 为架子和试管返回独立的分割绑定，Python cell 用 `locate_candidate` 将选中的原图掩码交给 HexaShell。重复读取架子绑定保留实例 1，新增的 SAM3 和 HexaShell 调用均为 0。L0 关系返回约 `[-246.3, -69.4, -18.8]` mm，L1 验证通过 94 个粗轮廓支持点，架子依赖从 v1 升至 v2。整次运行有 7 次真实 SAM3 调用、2 次 HexaShell 测量、0 次 RoMa、0 次主模型调用、0 个动作步。 [生产调用链结果](outputs/gaph-v3-architecture-full/task-geometry.json) · [OpenVL 事件](outputs/gaph-v3-architecture-full/openvl_visual/events.jsonl) · [共享观测和程序事件](outputs/gaph-v3-architecture-full/hexashell-perception.jsonl)

复跑时在已有渲染同步的 RoboDojo 评测副本中启动，使用已在运行的 HexaShell SAM3 服务，以及可导入 `openvlharness` 和 `pycocotools` 的 RoboDojo Python。将 `GAPH_ROOT` 设为本分支工作区，将 `HEXASHELL_ROOT` 设为现有上游源码目录。

```bash
PYTHONPATH="$PWD:$PWD/XPolicyLab:$HEXASHELL_ROOT:$GAPH_ROOT/source/src${PYTHONPATH:+:$PYTHONPATH}" \
  PYRUALEAN_HEXASHELL_SAM3_URL=http://127.0.0.1:18300 OMNI_KIT_ACCEPT_EULA=YES \
  python "$GAPH_ROOT/validation/failure-replay/gaph_task_geometry.py" --headless \
  --kit_args='--/app/updateOrder/checkForHydraRenderComplete=1000 --/app/renderer/waitIdle=true --/app/hydraEngine/waitIdle=true' \
  --out "$GAPH_ROOT/outputs/gaph-v3-task-geometry-rerun" --layout 0 --seed 0
```

近期接口回归通过 182 项，覆盖 OpenVL 路由与 fusion 接入、操作标识、参考实例依赖、L1/L2 来源、重测提交、双臂附件、视差信息增益、抓取候选状态、原生预检和短抬验证。原专项入口另通过 252 项，两组测试有重叠。既有 18 个冻结目标的结果见上文，本轮工作区缺少原冻结输入目录，未重新执行该批。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$HEXASHELL_ROOT:source/src" python -m pytest -q \
  source/tests/test_gaph.py source/tests/test_lift_tracking.py \
  source/tests/test_sam3_grasp.py source/tests/test_robodojo_motion.py \
  source/tests/test_openvl_routed.py source/tests/test_v17_ablation.py
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$HEXASHELL_ROOT:source/src" python validation/perception-loop/run_checks.py
```

同一版本另在 RoboDojo `general_pickup` layout 15、评测 seed 0，用实际 RGB、现有候选生成和原生动作栈抓笔。固定诊断程序选择首个 `READY` 候选，预抓、下探、闭爪、试抬均返回 `OK`。绑定目标的可见点确认短抬，继续运输后目标总共抬起 104.29 mm，原评价器 100 分，成功 1/1，40 个动作步，零主模型调用。该诊断只用 observed 模式，场景真值仅在评价侧读取。 [动作、视觉与评分记录](outputs/gaph-v3-architecture-grasp/oracle-results.json)

在同一个 RoboDojo 评测副本复跑该组时，将上述仿真入口改为 `validation/failure-replay/gaph_oracle.py`，参数使用 `--layout 15 --seed 0 --query pen --modes observed`，并指定一个新输出目录。

## 本机续验

在 `28eb3ad` 的 GAPH 分支上继续验证。将设计使用的 HexaShell `06eb49f` 加入策略 Python 的导入路径，并用本机已有的 SAM3 权重启动上游分割服务。此前因缺少 `hexashell` 导入而跳过的共享掩码测试通过。原专项回归 252 项通过，GAPH、HexaShell 抓取和感知接入三个测试文件共 46 项通过。

仿真使用本机 RoboDojo/Isaac Sim 的独立运行副本，`general_pickup`、layout 23、评测 seed 0、qwen3.8-flash、180 秒、最多 8 次主请求。第一次启动未继承现有 RoboDojo 启动脚本的许可证设置，客户端在首帧前退出。继承相同设置后，评测脚本在副本中实际将环境数设为 1，原 RoboDojo evaluator 完成打分。

| 运行 | 实际结果 | 本地日志 |
| --- | --- | --- |
| 单环境启动验证 | 39 个环境步，原评价器 0/1。Agent 使用了不受支持的几何字段，未触发 L2。 | [汇总](outputs/gaph-v3-l2-local-single/panel.json) |
| 明确请求 `region_3d` 的在线诊断 | 24 个环境步，原评价器 0/1。同一主 Agent 在关联的头部和腕部观测上收到 `NEED_GEOMETRY_PROGRAM`，生成首稿并修订一次。首稿的 `choose` 使用了非法字段，修订稿缺少 `trim.fraction`，两次均在执行前被拒绝。最终返回预算耗尽，未向状态提交派生证据。 | [汇总](outputs/gaph-v3-l2-local-region/panel.json) · [几何事件](outputs/gaph-v3-l2-local-region/l2/hexashell-perception.jsonl) |
| 明确图程序参数后的复跑 | 0 个环境步，原评价器 0/1。Agent 收到 L2 请求后使用了 `robo.run_geometry_program`，当时程序入口只注册在 Python 全局命名空间，调用触发 `AttributeError`。已补齐相同的 `robo` 方法，并在 L2 请求中返回入口和实际有证据的点集来源。 | [汇总](outputs/gaph-v3-l2-local-typed/panel.json) · [模型会话](outputs/gaph-v3-l2-local-typed/l2/messages.json) |
| 补齐提交入口后的 L2 闭环 | 55 个环境步，原评价器 0/1。模型生成 `outline → bounds`，执行器独立验证了 77 个轮廓支持点，提交 `COARSE_VISUAL_HULL` 并将目标状态从 1 更新到 2。原 `region_3d` 查询返回 `OK`。随后三次抓取查询均无可执行候选。 | [汇总](outputs/gaph-v3-l2-local-robot-tool/panel.json) · [几何事件](outputs/gaph-v3-l2-local-robot-tool/l2/hexashell-perception.jsonl) · [模型会话](outputs/gaph-v3-l2-local-robot-tool/l2/messages.json) |

这些单局记录用于诊断在线接入。诊断任务指令显式指定几何查询字段和调用入口，模型根据当前观测自行编写和修订图。完整的模型会话、仿真日志及录像保存在本机 `outputs/`。

最终诊断局的配置 SHA-256 为 `32ff29ef90ea81cf2a6fe46b50eaa9e62caa6350c9b25711b8f6df113c9d364d`，在线请求 ID 为 `9d43330edc264477`，程序 SHA-256 为 `8698f5d09234427e2a5a14c707442e54b6d269f285453052a8ee119e1830ca9d`。整局 78.57 秒，主模型 8 次请求，输入 287,527 token、输出 1,586 token。其中一次 L2 专用续接等待 2.93 秒，图程序执行并校验用时约 0.87 ms。SAM3 实际调用 11 次，缓存命中 2 次。

抓取阶段的阻塞可定位到夹爪接触几何。最后一次候选查询的 64 个采样全部报告 `jaw_clearance_uncertain`，无候选进入原生预抓和下探，未闭爪或短抬。RoMa 需要在策略环境提供 `romatch`，并在 `TORCH_HOME/hub/checkpoints` 提供 `roma_indoor.pth` 与 `dinov2_vitl14_pretrain.pth`。本机诊断使用已有资产，未进行新的 M3–M6 配对或 O1/O2 对照。

最终诊断可用当前 `gaph_episode.py` 复跑。沿用上面的 RoboDojo、HexaShell、SAM3 与模型环境配置。

```bash
python validation/perception-loop/gaph_episode.py \
  --out outputs/gaph-v3-l2-replay --source /path/to/RoboDojo \
  --task general_pickup --layout 23 --seed 0 --budget-s 180 --requests 8 --modes l2 \
  --instruction 'Pick up the golden waffle cookie by 10 cm. In your first Python cell, locate the cookie with robo.locate("golden waffle cookie", camera="cam_head") and query its instance ID using robo.task_geometry(instance_id, required_fields=["region_3d"]). If it returns NEED_GEOMETRY_PROGRAM, generate a graph from the reported available point sources and submit it in the same session with robo.run_geometry_program(request_id, program). Use the returned query result or report the explicit failure. Then continue the pick using the GAPH staged grasp tools.'
```

## 配齐 RoMa 后的同场景复跑

策略环境安装了 RoMa 上游固定提交 [`77f8d68`](https://github.com/Parskatt/RoMa/tree/77f8d68803526dcddfd9b7a46bc76125bdc25f15)。PyPI 的 `0.1.2` 发布包缺少本分支调用的 `do_compile` 参数。固定提交构建的版本号仍显示 `0.1.2`。安装只补充了 GAPH 推理用依赖，保留原有的 CUDA PyTorch 和 headless OpenCV。

权重目录为 `/home/yuxin/code/.robodojo-tools/torch-gaph/hub/checkpoints`。策略进程的 `TORCH_HOME` 指向 `/home/yuxin/code/.robodojo-tools/torch-gaph`。

| 权重 | SHA-256 |
| --- | --- |
| [`roma_indoor.pth`](https://github.com/Parskatt/storage/releases/download/roma/roma_indoor.pth) | `4d3dca889ae1ef245123dc62aab914475c7bbf41f2c8002606450fb6cf2d91e6` |
| [`dinov2_vitl14_pretrain.pth`](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth) | `d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428` |

用上一局保存的头部和左腕 RGB 做了单独的 CUDA 权重加载与双向匹配检查，四个输出张量全部有限，含首次加载用时 6.34 秒，峰值已分配 4,381 MiB、峰值预留 6,596 MiB。RoMa/GAPH 专项测试 44 项通过。复跑沿用上一局的任务指令、layout 23、评测 seed 0、模型及 180 秒和 8 次主请求预算。为给同一块 GPU 上的仿真器和 SAM3 留显存，复跑参数增加 `--roma-device cpu`，策略环境设置 `OMP_NUM_THREADS=8`、`MKL_NUM_THREADS=8`。

| 环境步 | RoMa 和观测结果 | 候选筛选 |
| --- | --- | --- |
| 0 | L2 图成功执行，原几何查询返回 `OK`。RoMa 用时 24.32 秒，1 个三维点通过复核，局部几何不足。 | 64 个样本中，32 个间隙不确定，32 个超出夹爪开口。 |
| 24 | 第一次补拍得到新帧，关联视角仍为 2 个。RoMa 用时 19.93 秒，6 个三维点通过复核，形成合格局部几何。 | 64 个样本中，46 个间隙不确定，18 个超出夹爪开口。 |
| 55 | 第二次补拍将关联视角从 2 个增加到 3 个，HexaShell 启发式误差由 2.8 mm 降到 1.1 mm。本实例的 2 次 RoMa 和 2 次补拍预算已用完。 | 64 个样本全部间隙不确定。最后一次查询返回 `BUDGET_EXHAUSTED`，原因是 `online_search_limit`。 |

最后一次查询中，一条居中候选诊断记录的夹爪开口为 88.7 mm，估计闭合方向跨度为 88.4 mm，单侧间隙为 0.15 mm，低于所需的 1.1 mm。三次查询均停在接触几何筛选，原生预抓规划、闭爪和短抬均未发生。原 RoboDojo 评价器完成一局，成功 0/1。该结果只覆盖这一布局和种子。

配置 SHA-256 为 `8addbc73593b40d243a69ef9a9d75f15edb2bc1114ae60553c2664c3d821e377`。整局 131.92 秒，主模型 8 次请求，输入 284,240 token、输出 1,484 token。复跑证据见[结果汇总](outputs/gaph-v3-l2-local-roma/panel.json)、[几何与候选事件](outputs/gaph-v3-l2-local-roma/l2/hexashell-perception.jsonl)和[CUDA 加载检查](outputs/gaph-roma-cuda-smoke.json)。

## AGP 同预算配对与几何瓶颈诊断

配对使用已知困难场景 `general_pickup` 的 layout 23，评测 seed 0，模型 seed 1700。所有组使用同一任务文本、qwen3.8-flash、180 秒、最多 8 次主模型请求、每次最多 1,400 个输出 token、相同的原 RoboDojo 评价器和动作接口。GAPH 组的 RoMa 都用 CPU。各 profile 仅按设计切换冻结程序库和在线生成入口，模型会看到相应的工具和提示差异。B0 使用原 RGB OpenVL 配置，B1 启用旧 HexaShell 路径，两组仍用自己的既有工具。这个场景与既有开发诊断相关，结果只用于首轮小样本对照。

```bash
python validation/perception-loop/gaph_episode.py \
  --out outputs/gaph-v3-paired-cookie --source /path/to/RoboDojo \
  --task general_pickup --layout 23 --seed 0 --budget-s 180 --requests 8 \
  --modes fast l1 l2 full_hybrid B1 --roma-device cpu \
  --instruction 'Pick up the golden waffle cookie by 10 cm. If task_geometry is available, request region_3d for the located instance before choosing a grasp. Use the available tools to resolve geometry requests or report their terminal failure, and continue the pick when supported.'
```

B0 另起同参数执行，仅将输出目录改为 `outputs/gaph-v3-paired-cookie-b0`，模式改为 `--modes B0`。单卡运行 B0 时停掉 HexaShell SAM3 进程，为原 RGB 路径的 SAM3 留出显存。

| 组 | 实际 AGP 路径 | 成功 | 仿真步 | 整局 / 策略耗时（秒） | 主请求 / 输入与输出 token |
| --- | --- | ---: | ---: | ---: | ---: |
| M3 · `fast` | 无 | 0/1 | 55 | 144.98 / 101.57 | 8 / 267,727 + 1,707 |
| M4 · `l1` | 冻结程序 `region-e4855019faa9`，L1 通过 | 0/1 | 24 | 96.47 / 54.28 | 8 / 268,706 + 1,242 |
| M5 · `l2` | 当前样本生成新图程序，L2 通过 | 0/1 | 24 | 97.68 / 57.95 | 8 / 265,920 + 1,633 |
| M6 · `full_hybrid` | 同一冻结程序通过，L2 未触发 | 0/1 | 55 | 126.67 / 86.39 | 8 / 269,951 + 1,698 |
| B0 · 原 RGB OpenVL | 无 | 0/1 | 65 | 115.88 / 68.03 | 8 / 301,794 + 2,327 |
| B1 · 旧 HexaShell（首次） | 无；第三次模型请求流式超时 | 0/1 | 0 | 99.60 / 59.84 | 3 / 41,572 + 164 |
| B1 · 旧 HexaShell（重跑） | 无；旧预检返回 `needs_observation` | 0/1 | 0 | 81.54 / 41.59 | 8 / 286,360 + 1,917 |

M3 的 `region_3d` 请求返回 `INSUFFICIENT_GEOMETRY`。M4、M5、M6 分别用 2.51、2.30、4.13 毫秒执行图程序并返回有效的粗三维区域。M5 另有一次主 Agent 几何续接，等待 3.37 秒，计入 8 次请求之内。M4 与 M6 的冻结程序命中均不产生额外几何模型请求。这四局均无可执行抓取候选。各组后续补拍次数和动作不同，单局整局耗时不能归因于 AGP 本身。

[配对配置哈希及原始汇总](outputs/gaph-v3-paired-cookie/panel.json) · [B0 汇总](outputs/gaph-v3-paired-cookie-b0/panel.json) · [B1 重跑](outputs/gaph-v3-paired-cookie-b1-retry/panel.json) · [L0 非抓取查询](outputs/gaph-v3-paired-cookie/fast/hexashell-perception.jsonl) · [L1 冻结程序命中](outputs/gaph-v3-paired-cookie/l1/hexashell-perception.jsonl) · [L2 在线合成与校验](outputs/gaph-v3-paired-cookie/l2/hexashell-perception.jsonl) · [Hybrid 选择 L1](outputs/gaph-v3-paired-cookie/full_hybrid/hexashell-perception.jsonl)

M3、M4、M5、M6 的 SAM3 新调用分别为 16、3、8、8 次，RoMa 调用为 2、1、1、2 次。M5 的在线程序对 77 个轮廓支持点求包围区域。M4 和 M6 使用的三步冻结程序还做了点集修剪。两种结果的证据等级均为粗视觉外壳，调用次数差异还包含本局各组不同的观察次数。

配对完成后补齐了两处接口契约。`READY` 和 `NEEDS_NATIVE_PRECHECK` 使用独立的结果列表。AGP 图可引用证据判断请求补拍，调度器仍独立检查剩余几何缺口与视点预算。专项测试覆盖新分支和旧图兼容；配对中的在线与冻结程序沿用原有节点。

同一 layout 23 的 Oracle 在独立 Isaac Sim 进程内运行。三组使用相同原生预检和动作栈、真实分割与实例关联，模型请求均为 0。O1 只替换目标中心；O2 替换目标中心、方向、边界尺寸和支持面。三组均在生成候选阶段结束，未执行动作，原评价器的终止成功判定均为 false。

| 隔离组 | 间隙不确定 | 超出夹爪开口 | 可执行候选 |
| --- | ---: | ---: | ---: |
| 实际观测 | 32 | 32 | 0 |
| O1 · 真值位置 | 16 | 48 | 0 |
| O2 · 真值包围体 | 0 | 64 | 0 |

O2 的水平包围体约为 96.09 × 91.71 mm。最窄方向的 91.71 mm 仍超过 X5 的 88.7 mm 开口。在当前采样与接触模型下，仅改善位置或补全这个包围体都无法解决抓取。该诊断使用的是包围体和当前候选族，结论限于本布局及这些夹持方式。O3 缺独立可信的抓取位姿标签。

首次在同一进程内连续重置各组时，RoboDojo 将第三次重置判为不稳定。复跑用 `--modes observed`、`--modes O1` 和 `--modes O2` 各启动一个进程，持续使用原 evaluator 的零延迟相机渲染设置。观测组写完有效 JSON 后在关闭仿真时达到外层超时，后两组分别保留了独立结果。 [观测组](outputs/gaph-v3-oracle-cookie-observed/oracle-results.json) · [O1](outputs/gaph-v3-oracle-cookie-O1/oracle-results.json) · [O2](outputs/gaph-v3-oracle-cookie-O2/oracle-results.json)

另外选择同任务 layout 15 的笔做动作链路诊断，只运行 `--modes observed --query pen`。控制器根据实测观测生成 `READY`，右臂依序完成预抓、下探、闭爪与短抬，仿真走了 36 步。独立评价侧确认目标上升 27.61 mm。生产视觉验证仍返回 `UNKNOWN`，因此诊断在短抬处结束，未执行 10 cm 任务抬升。原评价器输出 0/1。 [动作与验证记录](outputs/gaph-v3-grasp-pen/oracle-results.json)

同一专项入口对原提交 `0f8a360` 的隔离导出和当前版本各通过 252 项。当前 GAPH、RoMa、原生 HexaShell 抓取和感知接线四个测试文件共 69 项通过。M0–M6 和关闭 RoMa、补拍、状态复用的配置均核对了实际开关。全库收集 1,863 项，仍有此前记录的 5 个历史导入错误。上文的 18 个冻结目标是已归档的回放，本机备有统计与程序库，缺少同一哈希的原始 RGB、掩码和标定包，因而没有重跑冻结集。 [旧版专项](outputs/gaph-v3-final-checks/baseline-0f8a360-with-fixtures.log) · [当前专项](outputs/gaph-v3-final-checks/final-focused-cpu.log) · [新增测试](outputs/gaph-v3-final-checks/final-gaph.log) · [收集日志](outputs/gaph-v3-final-checks/final-collection.log)

## 操作闭环续验

短抬增加了只在掩码结果未决时启用的绑定点跟踪，复用原生动作已经产生的 RGB 和腕部状态。点来自闭爪前已匹配的目标掩码，经双向光流和逐帧机器人遮挡筛选，在两个抬升高度分别检验随腕和静止假设。如果掩码有相互矛盾的身份结果，或短抬中丢失持物信号，跟踪不能确认。该检查不使用 CoTracker3、隐藏物体位姿或原评价器结果。

在 layout 15 的同一固定控制诊断中，笔的右腕保留了 32 个实例点。在约 13.0 mm 和 27.6 mm 的抬升高度，第二帧随腕残差中位数为 0.49 px，静止残差为 55.55 px。生产验证返回 `confirmed`，控制器才执行后续 8 cm 运输。隔离评价侧测得目标总抬升 **104.29 mm**，原 RoboDojo 评价器 **100 分，成功 1/1**。 [完整动作证据](outputs/gaph-v3-bound-lift-pen/oracle-results.json)

AGP 的校验长轴现在可以增加横向闭合方向，空间分布充分的局部表面点可以增加接触点采样。视觉外壳给出的方向继续采用粗证据等级，仅在修剪后轴与完整轮廓相符时接受。所有新增采样继续使用完整的目标包围体、夹爪尺寸、原生 IK 和碰撞路径，候选日志可复核采样使用的程序证据 ID。

在真实主 Agent 运行中，两组都显式请求笔的 `axis`，并为隔离 AGP 关闭 RoMa，使用相同的 180 秒、8 次主请求和 layout 15 / seed 0。`fast` 走到闭爪，未执行试抬。`l2` 在线合成并校验轮廓轴，走完闭爪和视觉短抬确认，到第 8 次请求结束时尚未发出最后的运输动作。后续单组诊断把条件化动作集中在同一个 Python cell，保持相同预算。Agent 在 **7 次请求、40 个仿真步**内完成在线合成、预抓、下探、闭爪、视觉短抬确认及最终抬升，原评价器 **1/1**。该局在取候选前重新绑定了同帧上质量更高的实例掩码，旧掩码产生的长轴按版本规则失效，最终选择的是 HexaShell 候选。新提示的单局结果支持工程闭环，无法单独归因给 AGP 选角。 [同预算诊断配对](outputs/gaph-v3-axis-pen-staged/panel.json) · [完成任务的 L2 诊断](outputs/gaph-v3-axis-pen-complete/panel.json) · [候选、短抬与重绑定事件](outputs/gaph-v3-axis-pen-complete/l2/hexashell-perception.jsonl)

用真实主 Agent 保存的图对实际观测做固定控制回放。笔场景的一次回放中，程序长轴产生了额外但未预检的候选。给可用程序方向保留原生预检机会后，另一次回放中的角度差过小，按角度去重。两次回放最终都选择了原 HexaShell 方向，均没有抬起目标。扳手场景 layout 29 两次重置都被原模拟器判为不稳定，因此未计为抓取失败。 [笔回放](outputs/gaph-v3-axis-native-pen/oracle-results.json) · [扳手重置错误](outputs/gaph-v3-axis-native-wrench-retry/oracle-error.json)

本轮感知回归通过 252 项，覆盖 AGP、RoMa、抓取、跟踪和接入的专项 104 项通过。回归覆盖了末帧掩码未决时的可见点确认、机器人遮挡时拒绝确认、粗轮廓轴消歧、程序几何新增候选及原生预检预算。 [感知回归](outputs/gaph-v3-operational-checks/focused.log) · [操作专项](outputs/gaph-v3-operational-checks/gaph.log)

## AGP 新候选的同预算抓取对照

在 RoboDojo `c3af1ac` 的 `general_pickup`、评测 seed 0 上筛了 17 个现有布局。将重复重置时的场景不稳定和显存耗尽作为基础设施结果记录。打蛋器 layout 11 在两次独立启动中都能测得目标，原始居中抓取姿态的俯仰、偏航和滚转为 `(90°, 63.4°, 0°)`。左右腕都无法到达该预抓姿态，最接近的位姿分别相差约 10 mm / 4° 和 9 mm / 6°。首个观测只有一个关联视角，候选接口也因此要求补拍。配对允许两组使用同一个主动补拍接口，也允许使用通过预检的倾斜候选。 [筛选汇总](outputs/gaph-v3-agp-preflight-screen/screen.json) · [独立预检](outputs/gaph-v3-agp-scout-11/screen.json) · [第二次独立预检](outputs/gaph-v3-agp-scout-whisk-view/screen.json)

两组每次从相同官方布局分别启动单环境，使用相同任务提示、qwen3.8-flash、模型 seed 1700、180 秒、最多 8 次主请求、每次最多 1,400 个输出 token。两组都关闭 RoMa 和冻结程序，配置只差在线 AGP 开关。生产 Agent 根据实际 RGB 和 SAM3 掩码观测生成图，使用原生预检和相同动作接口，由原 RoboDojo 评价器独立判断 10 cm 任务抬升。候选选择优先检查引用程序证据的候选，再使用原感知候选。以在线程序输出的 `evidence_id`、选中的 `candidate_id`、各动作阶段和视觉短抬结果串起证据。

首轮配对中，两组的补拍都将关联视角从 1 个增加到 2 个。`fast` 找到可预检的倾斜姿态，但在不可用的程序接口上消耗了请求，未执行已发现的候选。`l2` 基于 59 个轮廓支持点计算了长轴和三维区域。长轴证据 `1875e706b2bd4461892b77d7` 将闭合方向从 64.6° 调整到 59.34°，新增 16 个样本，全部被筛除。Agent 选择了来源为 `hexashell` 的候选 `ddd1437ed48e7a339cfb3bd9`，实际预抓被路径检查阻挡。两组原评价器均为 0/1，闭爪与短抬均未发生。 [首轮提示](outputs/gaph-v3-agp-matched-whisk-instruction.txt) · [首轮汇总](outputs/gaph-v3-agp-matched-whisk/panel.json) · [首轮 L2 证据](outputs/gaph-v3-agp-matched-whisk/l2/hexashell-perception.jsonl)

复跑给两组相同的观测和抓取 Python cell，并保留 L2 的自主编图。两组在环境步 0 都测得同一个目标中心与 63.4° 原偏航角，24 步补拍后都关联到两个视角。独立启动后的观测有小幅差别，`fast` 和 `l2` 实测偏航分别为 63.9°、64.0°，误差估计均由 10.2 mm 降至 2.5 mm。复跑 `l2` 的图从 46 个轮廓支持点得到长轴和三维区域，生成的闭合方向为 61.42°，与当前 HexaShell 方向相差 2.58°。采样器在 3° 内去除重复方向，因此程序方向在本次产生 0 个样本。程序长轴证据 `da1733e759d94be6c9f3aab0` 与区域证据 `4aadae355c7f01e32cbdf60e` 均未进入选中候选的证据引用。

| 复跑组 | 预检通过 / 待预检 | 选中候选 | 候选动作 | 原评价器 | 仿真步 / 请求 / 整局秒 |
| --- | --- | --- | --- | --- | --- |
| `fast` | 2 / 3 | HexaShell `91b449ebea758ccb28a25503` | 预抓、下探成功，闭爪未夹住，未短抬 | 0/1 | 128 / 8 / 131.58 |
| `l2` | 2 / 3 | HexaShell `c6e9c0325d57f9d704db5552` | 预抓、下探成功，闭爪未夹住，未短抬 | 0/1 | 93 / 8 / 124.67 |

候选闭爪均返回 `missed_contact`。两组 Agent 后续自行尝试了普通位姿控制，这些动作计入整局步数和原评价器得分。候选链的闭爪与短抬以绑定 ID 的原生事件为准。两次测试表明这个布局的在线图能生成并提交经校验的粗几何，当前采样和预检仍未得到可执行的程序候选。该结论只覆盖此布局与本次预算。 [复跑提示](outputs/gaph-v3-agp-matched-whisk-rerun-instruction.txt) · [复跑汇总与配置哈希](outputs/gaph-v3-agp-matched-whisk-rerun/panel.json) · [fast 动作证据](outputs/gaph-v3-agp-matched-whisk-rerun/fast/hexashell-perception.jsonl) · [L2 程序与动作证据](outputs/gaph-v3-agp-matched-whisk-rerun/l2/hexashell-perception.jsonl)

本轮用 HexaShell 依赖运行感知、抓取、跟踪和几何回归共 81 项，全部通过。两条验证脚本通过 Python 编译检查。

## 接触失败恢复续验

本轮在 `codex/perception-transfer-study` 的 `28eb3ad` 工作树上继续修改。主 Agent 可从观测支持的点中自行选择轴向区段并生成局部采样种子。恢复查询只接受真实空夹的候选 ID。重新测量同一目标后，先查可用的局部几何，证据不足时返回有预算的补拍或程序请求。程序若通过几何校验但新候选未通过几何筛选与原生检查门槛，可在剩余提交次数内修改。提交前保留旧状态与全目标碰撞模型。

沿用打蛋器布局 11、评测 seed 0、模型 seed 1700、qwen3.8-flash、180 秒、8 次主请求和每次 1,400 个输出 token。两组都关闭 RoMa 和冻结库。共同提示根据实际动作反馈继续，几何字段由运行时返回。两组独立启动，由原 RoboDojo 评价器评分。

| 组 | 实际的候选执行与调度 | 短抬确认 | 原评价器 | 仿真步 / 主请求 / 整局秒 | 输入 / 输出 token |
| --- | --- | --- | --- | --- | --- |
| `fast` | 首次预抓成功，下探中断。之后以该失败 ID 请求接触恢复被拒绝，另一次显式补拍后仍无可执行候选。 | 0 | 0/1 | 96 / 8 / 111.62 | 393,512 / 2,816 |
| `l2` | 首次预抓中断。第二候选下探成功，闭爪失败。打开该侧夹爪后重测，补拍后请求 `contact_center`，主 Agent 在最后一条请求中查看相机，图提交 0 次。 | 0 | 0/1 | 99 / 8 / 107.55 | 379,622 / 2,159 |

L2 中，环境步 83 记录候选 `4da3dc6061522ce5c53172bc` 空夹，步 89 关联原实例，步 99 满足补拍信息增益后实际发出 `NEED_GEOMETRY_PROGRAM`。失败原因、接触位置、当前观测、可用点集、几何字段及剩余提交数均传回主会话。两组走到的控制阶段不同，本次配对不能估计 L2 对接触恢复成功率的影响。复跑后加入更靠近主模型请求的短续接提示，提示可直接提交并在同一 cell 中消费 `query_result`。此提示与补拍后预算沿用已做软件回归，本轮无额外付费模型复跑。 [同预算配置与结果](outputs/gaph-v3-contact-recovery/panel.json) · [L2 原生轨迹](outputs/gaph-v3-contact-recovery/l2/hexashell-perception.jsonl) · [共同提示](outputs/gaph-v3-contact-recovery-instruction.txt)

使用同一手写图对两个独立 RoboDojo 进程中的实际 RGB 和 SAM3 关联掩码做预检，LLM 请求数为 0。打蛋器的粗外壳只有 20 个探点，轴拟合退化，接触字段未通过校验。铲子 layout 32 的粗外壳有 79 个探点，其中 16 个支持选定区段。种子与测量中心横向相差约 60 mm，形成 6 个待预检候选，首轮原生预检通过数为 0。这些待检项未进入默认 Top-5，也未执行抓取。 [固定图](outputs/gaph-v3-contact-checks/section-graph.json) · [打蛋器预检](outputs/gaph-v3-contact-checks/replay-11/screen.json) · [铲子预检](outputs/gaph-v3-contact-checks/replay-32/screen.json)

原感知回归 252 项通过。GAPH、抓取、跟踪、现有几何和 OpenAI 主运行时专项 115 项通过。 [原感知回归](outputs/gaph-v3-contact-checks/focused-final.log) · [专项回归](outputs/gaph-v3-contact-checks/gaph-final.log)

沿用上述 RoboDojo、HexaShell、SAM3 与模型配置。配对命令读取同一个本地提示文件。

```bash
python validation/perception-loop/gaph_episode.py \
  --out outputs/gaph-v3-contact-recovery-repeat --source /path/to/RoboDojo \
  --task general_pickup --layout 11 --seed 0 --budget-s 180 --requests 8 \
  --modes fast l2 --no-roma \
  --instruction "$(cat outputs/gaph-v3-contact-recovery-instruction.txt)"
```

## 续接提示版本同场景复跑

用含 `gaph_decision_context` 的工作树复跑 `general_pickup` 的打蛋器布局 11。保持 RoboDojo `c3af1ac`、评测 seed 0、模型 seed 1700、qwen3.8-flash、每组 180 秒、8 次主请求及每次 1,400 个输出 token。沿用上次共同提示文件，两组均关闭 RoMa 和冻结库。使用上一节命令，将输出目录改为 `outputs/gaph-v3-contact-continuation-whisk`。两组的配置哈希与加提示前各自的配置一致。

| 组 | 选中候选与原生动作 | L2 请求 / 提示注入 / 图提交 | 新候选进入动作链 | 闭爪 / 短抬 | 原评价器 | 仿真步 / 请求 / 整局秒 |
| --- | --- | --- | --- | --- | --- | --- |
| `fast` | HexaShell `f02edbf6c8d8d2585822d839`。预抓成功，下探被拦截。 | 0 / 0 / 0 | 0 | 0 / 0 | 0/1 | 67 / 8 / 105.55 |
| `l2` | HexaShell `1dc86984c1e0db3efbd7f62a`。预抓成功，下探被拦截。 | 0 / 0 / 0 | 0 | 0 / 0 | 0/1 | 79 / 8 / 111.68 |

两组首轮补拍均将关联视角从 1 增至 2，并各得到 3 个 `READY` 候选。实际下探均在环境步 57 结束，原生执行反馈为 `blocked=true`、`MOTION_FAILED`。这一步发生在闭爪之前。L2 用该次下探失败的 ID 请求接触恢复，接口返回 `no_matching_coarse_missed_contact`。后续重定位给出 5 个待预检的 HexaShell 候选。最后一次主模型请求尝试了其中 3 个，两个因闭合扫掠碰支撑面被拒，一个因闭合扫掠碰到已测物体被拒。其余两个未预检。

L2 原生轨迹中没有 `NEED_GEOMETRY_PROGRAM`，主运行时没有 `gaph_decision_context`，也没有可归因到在线程序的候选证据 ID。这次卡在实际下探，无法评价续接提示能否促成及时提交。两组输入 / 输出 token 分别为 `fast` 389,092 / 2,244、`l2` 379,413 / 2,418。 [配对汇总和配置哈希](outputs/gaph-v3-contact-continuation-whisk/panel.json) · [fast 原生轨迹](outputs/gaph-v3-contact-continuation-whisk/fast/hexashell-perception.jsonl) · [L2 原生轨迹](outputs/gaph-v3-contact-continuation-whisk/l2/hexashell-perception.jsonl) · [L2 主模型事件](outputs/gaph-v3-contact-continuation-whisk/l2/openai_events.jsonl)

## 下探跟踪修复

用旧 L2 局归档的补拍、预抓和下探动作做零 LLM 请求回放，保持 layout 11、评测 seed 0 与原控制入口。跟踪记录从每次原生动作的关节读数重算末端位置。PhysX 接触报告只在独立诊断进程中读取。

旧逻辑只依据最大关节误差低于 0.01 rad 来结束等待。该轨迹中，5 个规划下探航点之后，末端跟踪误差从 19.66 mm 降到 12.48 mm、8.03 mm。最后一次读数的最大关节误差为 0.00899 rad，控制器提前停等，随后用 5 mm 的末端跟踪限制报 `blocked`。整段下探没有机械臂接触报告。8.03 mm 是测到的执行偏差。动作原语的目标到达判断和规划终点跟踪各有阈值，所以同一次返回同时含 `reached=true` 和 `blocked`。

修复后，停止等待同时要求关节误差低于原 0.01 rad、末端跟踪误差在原 5 mm 以内。没有改变路径预检、动作预算或最多 8 次的末端稳定动作上限。同一轨迹的误差继续降到 5.47 mm、3.99 mm，最终 `reached=true`，无 `blocked`。两版执行前缀和 5 个下探航点一致。原生动作日志现在保留末端跟踪误差和稳定动作次数。运动、抓取和感知专项 145 项通过。 [修复前追踪](outputs/gaph-v3-descent-diagnostic/tracking-before.json) · [修复后追踪](outputs/gaph-v3-descent-diagnostic/tracking-after.json) · [专项回归](outputs/gaph-v3-descent-diagnostic/focused.log)

修复后用上一节相同场景、提示、两个配置和预算复跑，输出目录为 `outputs/gaph-v3-whisk-descent-fixed`。两组均完成原生下探，末端跟踪误差分别为 4.93 mm、4.02 mm，均未触发 `blocked`。原感知回归 252 项通过。 [回归日志](outputs/gaph-v3-descent-diagnostic/perception-regression.log)

| 组 | 选中候选 | 闭爪与短抬 | L2 请求 / 提示注入 / 图提交 | 原评价器 | 仿真步 / 主请求 / 整局秒 |
| --- | --- | --- | --- | --- | --- |
| `fast` | HexaShell `1e7f86e2d34b27f6d989baa3` | 闭爪为空，返回 `missed_contact`，未试抬 | 0 / 0 / 0 | 0/1 | 70 / 8 / 95.73 |
| `l2` | HexaShell `dd6e4c6eeb5d15f4db89ba3c` | 闭爪时持物信号为真。末端抬高 25.37 mm 后信号丢失，视觉结果为 `unknown` | 0 / 0 / 0 | 0/1 | 88 / 8 / 121.64 |

`fast` 空夹后重测返回 `extent_uncertainty`。`l2` 选中的候选只引用 HexaShell 的两个观测证据 `24:2` 和 `24:3`。短抬丢失持物信号发生在闭爪之后，当前空夹恢复入口没有发出接触几何请求。L2 后续重新定位为实例 `2`，该实例的候选因夹爪净开口和可达性被筛除。没有观测到在线程序候选通过预检或被选中。 [同预算配对汇总](outputs/gaph-v3-whisk-descent-fixed/panel.json) · [fast 动作轨迹](outputs/gaph-v3-whisk-descent-fixed/fast/hexashell-perception.jsonl) · [L2 动作与视觉验证轨迹](outputs/gaph-v3-whisk-descent-fixed/l2/hexashell-perception.jsonl)

## 短抬失持诊断与恢复

独立 RoboDojo 进程用已归档的补拍、预抓、下探、闭爪和短抬命令复现上轮 L2 局，LLM 请求为 0。闭爪第 64 步的归一化开度为 0.2311，对应日志估算间距 27.5 mm。打蛋器仿真参考点相对下探前水平移动约 8.52 mm，竖直只升约 0.10 mm。短抬的四个动作持续发送闭合命令，实测开度依次为 0.1484、0.0206、0、0。手腕实际上升约 25.37 mm，目标参考点在此期间最高只升 0.53 mm，终点只升约 0.12 mm。闭爪时的读数反映短暂受阻，夹持未带动目标随腕抬起。回放没有取得可定位手指接触点的力记录。仿真目标位姿仅在隔离评测侧使用。 [逐步回放](outputs/gaph-v3-short-lift-diagnostic/replay-with-contact.json)

当粗几何候选闭爪一度报持物、按阶段完成短抬后确认该信号丢失，GAPH 以 `lost_holding_after_short_lift` 记录可观测事实，并返回该候选的几何恢复信息。仍须明确打开该夹爪并重测同一实例。仅有图像未决或开度读取缺失时，接口不会以失持为由发起几何恢复。软件回归覆盖实例与观测更新、拒绝运输、续接几何查询，以及重复验证不重复记失败。 [专项回归](outputs/gaph-v3-short-lift-diagnostic/focused.log)

### 同场景同预算复跑

两组分别运行 `general_pickup` 打蛋器布局 11、评测 seed 0、模型 seed 1700、qwen3.8-flash，最多 180 秒、8 次主请求和每次 1,400 个输出 token。配置与下探修复复跑相同，两组均关闭 RoMa 和冻结库。共同任务提示增加了短抬失持时使用恢复接口的分支，两组读取同一提示。专项回归 98 项和原感知回归 252 项通过。 [共同提示](outputs/gaph-v3-short-lift-recovery-instruction.txt) · [感知回归](outputs/gaph-v3-short-lift-diagnostic/perception.log)

| 组 | 首次尝试 | 几何程序与候选 | 视觉验证 | 原评价器 | 仿真步 / 主请求 / 整局秒 |
| --- | --- | --- | --- | --- | --- |
| `fast` | 下探成功，闭爪空夹 | 重测后尺寸证据不足，后续无可执行候选 | 未短抬 | 0/1 | 69 / 8 / 108.62 |
| `l2` | 原 HexaShell 候选闭爪、短抬后失持 | 第 7 次请求提交图，3 个新候选通过预检。第 8 次请求选中一个，完成闭爪和短抬 | `wrong_object` | 0/1 | 105 / 8 / 121.63 |

L2 在仿真步 69 对右臂候选 `399f4bd34a512f800cbf94a6` 记录失持，随后打开同侧夹爪并重测实例 `1`。仿真步 85 补拍后，头部和双腕共三个关联视角用于几何请求 `22d21ad9223d4c2e`。第 5 次主请求前的续接提示确实注入。第 5、6 次请求用于检查工具，第 7 次请求提交图。图程序从 94 个粗轮廓支持点中修剪得到 75 个点，生成距失败位置约 74.6 mm 的接触采样点。独立校验把状态版本从 6 升至 7，接触证据 ID 为 `ff065149d2e6e5ed81b74520`。

左臂候选 `14558a41b01d7f08f2b569c7` 引用该证据。预抓、下探、闭爪、短抬依次返回 `OK`，正式局手腕上升 27.44 mm。头部画面的掩码仍与打蛋器原位置的投影匹配，验证器返回 `wrong_object`，因此没有继续运输。输入 / 输出 token 分别为 `fast` 375,512 / 2,453、`l2` 397,461 / 2,351。 [配对与证据 ID 汇总](outputs/gaph-v3-whisk-short-lift-recovery/panel.json) · [L2 原生事件](outputs/gaph-v3-whisk-short-lift-recovery/l2/hexashell-perception.jsonl) · [续接提示事件](outputs/gaph-v3-whisk-short-lift-recovery/l2/openai_events.jsonl)

再用同一布局回放归档动作，逐步记录刚体位姿。前缀、闭爪和短抬动作步数以及闭爪读数与正式局一致。第二次短抬从步 103 到 105，打蛋器参考点升高 17.90 mm，转动约 6.60°，其余 9 个刚体在同一段内没有抬升。以闭爪时的 TCP 作为打蛋器上的参考点，使用刚体位姿换算后，该点上升 26.40 mm，与实测 TCP 的距离为 1.70 mm。独立回放支持目标随腕短抬，生产视觉验证仍然错误拒绝了这次抓取。原任务的 10 cm 抬升没有执行。 [AGP 候选物理回放](outputs/gaph-v3-short-lift-diagnostic/agp-candidate-replay.json)

```bash
python validation/perception-loop/gaph_episode.py \
  --out outputs/gaph-v3-whisk-short-lift-recovery-repeat --source /path/to/RoboDojo \
  --task general_pickup --layout 11 --seed 0 --budget-s 180 --requests 8 \
  --modes fast l2 --no-roma \
  --instruction "$(cat outputs/gaph-v3-short-lift-recovery-instruction.txt)"
```

## 短抬身份验证修复

上次正式 L2 局头部视角的原位掩码重叠为 0.789，随腕预测返回 `out_of_view`，两种预测没有在可观测空间形成有效对照。旧规则仍投了 `stationary`，其他视角未决，夹爪持物时因此判为 `wrong_object`。刚体回放显示打蛋器绕夹持位置转动约 6.60°，其轮廓并未完全随腕平移。

短抬现在在随腕投影不可观测时保留未决。仍有持物信号且没有身份冲突时，补充使用两个抬升高度的绑定特征。允许物体相对夹持处发生有限角度的转动，用一部分点估计转动、用留出点评估随腕和静止假设。至少两个标定视角需要支持。已有可见而分离的静止证据仍可拒绝错物。该流程复用短抬时已有的 RGB、关节和原实例掩码。

按原候选归档动作重新采集 RGB，修复后得到 `confirmed`，证据来源为 `bound_multiview_pivot`。头部视角 5 个留出点里 4 个支持，右腕 4 个留出点全部支持。末帧重投影误差中位数分别为 0.57 / 1.64 px，静止假设为 3.30 / 4.78 px。该判断只读实际观测，隔离回放的刚体真值用于评估。专项 116 项通过，包括遮挡、实际静止和视角冲突测试。 [RGB 验证回放](outputs/gaph-v3-short-lift-diagnostic/verification-pivot-final.json) · [专项回归](outputs/gaph-v3-short-lift-diagnostic/verification-tests.log)

### 修复后正式同预算配对

继续使用打蛋器布局 11、RoboDojo `c3af1ac`、评测 seed 0、模型 seed 1700、qwen3.8-flash，每组上限 180 秒、8 次主请求、每次 1,400 输出 token。两组均关闭 RoMa 和冻结库。共同任务提示把通过短抬验证后的额外手腕高度目标从 0.08 m 改为 0.10 m，给估计误差和目标转动留出余量，正式得分仍由原 RoboDojo 评价器给出。原感知回归 252 项通过。 [共同提示](outputs/gaph-v3-pivot-verification-instruction.txt) · [感知回归](outputs/gaph-v3-short-lift-diagnostic/verification-perception.log)

| 组 | 候选与验证 | 在线图提交 | 官方结果 | 仿真步 / 主请求 / 整局秒 |
| --- | --- | --- | --- | --- |
| `fast` | HexaShell `188fb87c507c42d7c3db66e6`。头部掩码验证 `confirmed` 后继续抬升。 | 0 | 100 分，1/1 | 73 / 2 / 71.51 |
| `l2` | HexaShell `4e8f02d0251e43bd755b75ef`。闭爪空夹，重测缺尺寸置信依据 `extent_uncertainty`，未短抬。 | 0 | 0 分，0/1 | 69 / 8 / 106.53 |

本轮正式 L2 局没有到达在线几何续接，也没有执行新候选。两局首选候选的名义接触高度分别为 801.6 mm 和 828.75 mm，两次独立观测产生了不同的初始抓姿。两组同预算，各自实际消耗分别为 47,270 / 680 和 391,801 / 2,287 输入 / 输出 token。 [正式配对汇总](outputs/gaph-v3-whisk-pivot-verification/panel.json) · [fast 原生事件](outputs/gaph-v3-whisk-pivot-verification/fast/hexashell-perception.jsonl) · [L2 原生事件](outputs/gaph-v3-whisk-pivot-verification/l2/hexashell-perception.jsonl)

### 归档 L2 候选的 10 cm 补验

单独回放上一轮在线生成并执行过的候选 `14558a41b01d7f08f2b569c7`。先按归档动作完成短抬，再用修复后的在线 RGB 代码验证，结果为 `confirmed`。直接保持原手腕方向和水平位置再抬 100 mm 不可达，原生逆运动学报告最近姿态差 26 mm 和 11°。按同一归档动作另起回放后，试查邻近运输目标，选中沿世界 Y 负向偏移 50 mm 的直线运输目标，保持原腕姿。路径经过原生逆运动学与已有观测空间预检。 [直接上抬诊断](outputs/gaph-v3-short-lift-diagnostic/verification-transport-replay.json)

运输过程中目标参考点比复位时升高 **104.65 mm**，原 RoboDojo 评价器成功判据为真，记录 **100 分**，最终夹爪仍有持物开度。评价器在环境步 112 停止接受后续动作。回放桥的动作结果仍按更远的规划终点计算 7.73 mm 跟踪差，记录了 `blocked`。任务成绩以原评价器为准。该补验使用归档的真实 L2 候选和零 LLM 请求，运输目标由独立诊断中的有界原生预检选出。 [归档候选验证与任务评分](outputs/gaph-v3-short-lift-diagnostic/verification-checked-transport.json)

```bash
python validation/perception-loop/gaph_episode.py \
  --out outputs/gaph-v3-whisk-pivot-verification-repeat --source /path/to/RoboDojo \
  --task general_pickup --layout 11 --seed 0 --budget-s 180 --requests 8 \
  --modes fast l2 --no-roma \
  --instruction "$(cat outputs/gaph-v3-pivot-verification-instruction.txt)"

# 在 RoboDojo 的离线评测副本启用原有渲染同步与 SAM3 配置
python "$GAPH_ROOT/validation/failure-replay/gaph_descent_diagnostic.py" --headless \
  --kit_args="--/app/updateOrder/checkForHydraRenderComplete=1000 --/app/renderer/waitIdle=true --/app/hydraEngine/waitIdle=true" \
  --calls "$GAPH_ROOT/outputs/gaph-v3-whisk-short-lift-recovery/l2/calls.jsonl" \
  --layout 11 --seed 0 --descent-call 42 --through-call 52 \
  --verify-query whisk --transport-m 0.10 --plan-transport --out /path/to/transport-replay.json
```
