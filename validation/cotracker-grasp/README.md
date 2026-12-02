# CoTracker3 抓取验证实验

最新状态：已打通原 PoS 完成审核。最终版木块在模型 seed 1700/1701 下均正确确认并正常结束（159/252 s）；较早修复版的标准起点试管抓取专项也通过（232 s）。两个角色实际收到相同实例运动测量与原图。正负例盲审核回放共 6 次尝试、5 次有效且判断正确、1 次工具格式无效；详见文末。默认开关仍关闭，DINOv2 与原关联阈值保留。

分支 `codex/cotracker-grasp`，基于提交 `1506d9f`。使用独立工作树，不包含主工作目录未提交的 perception-loop / completion 修复。

本版将 CoTracker3 作为现有 `InteractionPerception → selected_motion` 的可选跟踪后端：SAM3 确认的预闭合实例提供 LK 同款内部角点，CoTracker3 跟踪原始 RGB，既有标定、关节状态和静止/随夹爪运动投影判据消费轨迹，再交给原有交互证据流程。保留 DINOv2，默认行为不变。

## 启用

需要开启已有 `interaction_perception` 配置（例如 `source/integrations/migrations/general_harness/ablation_fusion_perception.json`）。在启动机器人策略进程前设置：

```bash
export PYRUA_LIFT_TRACKER=cotracker3
export PYRUA_COTRACKER_CHECKPOINT=/absolute/path/to/scaled_online.pth
export PYRUA_COTRACKER_DEVICE=cuda
# 将官方 co-tracker 源码根目录加入 PYTHONPATH，再运行现有任务入口。
```

官方模型代码为 facebookresearch/co-tracker，本次实际推理使用版本 `82e02e8029753ad4ef13cf06be7f4fc5facdda4d`。代码和权重均需预先安装，不自动联网下载。模型依赖 torch、einops 等官方依赖。DEVICE 默认 cpu；cuda 由调用者绑定可用设备。移除 `PYRUA_LIFT_TRACKER` 或设为 `lk` 即恢复原路径。

实验模式在已有 `contact_frame` 钩子上采头部图，保持每个观测的相机标定和机械臂状态。输入限制为 3–64 帧；65 帧哨兵使超长运动返回 unknown，避免截掉中间帧后仍宣称身份连续。缺图、模型缺失、输出错位也返回 unknown。图像缓冲复制后保存，避免底层复用。没有增加机器人动作。

模型使用 online checkpoint，在动作完成后的短片段上分窗口回放，不是实时控制。遮挡预测不作为可见证据，失去可见性的点在本次证明中持续失效。模型可见标记不保证身份正确，静止/随动判据仍是启发式证据。该模式保留原有外观验证与夹爪检查，报告 tracker 字段表示所选后端，不保证最终结论来自跟踪。

## 实际验证

- `source/tests/test_cotracker_tracking.py` 与原 `test_lift_tracking.py`：22 passed。覆盖静止/随动、遮挡失效、默认兼容、头部采样接线、缓冲复制和回调恢复。
- 本机尝试扩展运行 `test_interaction_loop.py` 时缺少 `openvlharness`，收集失败；未把它计作通过。
- 真实模型在已有 16 帧按压失败录像上运行新运行时适配器，9 个相同内部角点，输出 `[16,9,2]`。两次 CPU 耗时 12.85 / 10.19 秒；最终模型可见点 6 个，持续可见点 5 个。见 `results/cpu-replay.json`，包含图像与权重 SHA256。
- 授权 GPU 3/4/5/7 当前都在计算，没有占用。本次使用 CPU；不据此推断 GPU 延迟。

这段录像没有跟踪真值，也不是带标注的短抬升。当前只证明实际模型接口、像素坐标和运行时适配器可运行；没有证明准确率、抓取成功率或结束审核改善。完整 PoS 在线任务、GPU 延迟及误确认率尚未验证。

## 下一轮对照

先录制并标注成功夹持、未抓起、抓错实例和滑落的头部短片段，同时保存标定、动作阶段与关节状态。冻结相同片段和 SAM3 种子，比较 LK 与 CoTracker3 的错误确认、unknown、耗时，再运行相同布局/模型预算的机器人专项。单独区分跟踪、外观和夹爪证据来源，避免把其他模块的确认计为跟踪改善。

## 2026-12-02 新增样本与对照

本轮已实际完成仿真采集和 GPU 录像对照。用户明确授权“等 1 卡跑完 就可以跑了”后，按物理 UUID `GPU-e5aabee3-f710-bdda-3eec-9638ee78e870` 排队、复查进程属主并取得合作锁。原抓取任务结束后还有导航场景进程占用，继续等待其退出，未停止或改动该任务。采集和对照的准入记录在 `results/collection-admission.json`、`results/comparison-admission.json`。

采集器重放一段已有公开动作，使用独立 RoboDojo 环境，不请求规划模型，不根据真值调整动作；SAM 掩码来自该动作原始参考帧。新增三段原始 RGB / 标定 / 实测关节片段，另存逐帧物体真值和动作记录：

| 受控条件 | 帧数（含接近上下文） | 事后真值 |
|---|---:|---|
| normal | 37 | 目标上升 69.85 mm，刚体跟随偏差 0.15 mm，carried |
| open_gripper_control | 34 | 目标高度不变，stationary |
| release_during_lift | 42 | 目标最高上升 43.70 mm 后落回桌面，dropped |

后两项是显式干预得到的负例，不是自然抓取失败/自然滑移；尚无新增错实例样本。标签是选定物体的运动状态，不是逐点跟踪真值。控制器只读取固定公开动作，隐藏物体位置只由事后 `label_sim.py` 使用。

本机数据在仓库根目录的 `outputs/cotracker-grasp/new-sim/`，预览在 `outputs/cotracker-grasp/previews/`；大文件未纳入 Git。原始每个 `clip.npz` 含 RGB、关节、K、相机位姿、估计 top_z、SAM 参考掩码和闭合结束索引。`truth.json` 单独存放评分真值，`actions.json` 存放实际执行反馈。`derive_short_clips.py` 从公开动作的闭合步数截取真正的预闭合/抬升区间；短片段明确保留 `reference_mask`，不能把历史掩码静默当成当前首帧掩码。

同帧、同角点、同标定和同判据的三段诊断结果为：LK **3/3 unknown**，CoTracker3 **3/3 unknown**。正常样本未确认；两个负例也未确认。CoTracker3 首段含加载 3.33 秒，后两段为 0.46 / 0.55 秒；LK 为 0.005–0.008 秒。仅三个受控样本，不能据此估计一般准确率。结果见 `results/new-comparison.json` 和 `results/new-labels.json`。

主要卡点是参考阶段只有 5 个内部角点；LK 在前 1–2 帧、CoTracker 在前 3 帧左右便低于既有 5 点判据。尚未形成可用于抬升检验的轨迹，所以没有证据支持迁移已提升性能。这个首轮是“早期 SAM 参考 → 接近 → 闭合 → 抬升”的连续身份压力测试，**并未替代运行时在预闭合帧重新关联实例的步骤，也不是完整 PoS 在线 A/B**。下一轮需要先解决预闭合可见目标的重新关联/补视角，再评估任务结束收益；不能用调低阈值强行制造确认。

同时从已有评测视频恢复 11 段片段（10 个 carried、1 个 unscored），核对逐步真值连续性、视频总帧数，以及掩码来源 PNG 的像素哈希和视频压缩误差。对照中 10 个可评分正例全部 unknown；那一段评分歧义的 tape 片段两者都 confirmed，不能计为正确确认。部分长片段或角点不足的输入按既有上限返回 unknown，保留在结果中。详见 `results/archive-*`；这些旧片段含更长接近上下文，与新样本不能视作独立随机试验合并报成功率。

相关测试更新为 **25 passed**，包括独立评分器对 carried / stationary / dropped 的已知物理轨迹检查。完整 PoS 在线 A/B 尚未执行。本分支继续作为实验，不合并到默认流程。

## 预闭合重新关联（第二轮）

已在 13 / 10 / 18 帧的预闭合短片段首帧上重新运行同一 SAM3 权重（CPU float32），使用历史掩码仅作位置先验，执行当前候选关联、机器人像素排除和角点选择。修复实验路径对“机器人区域覆盖较多”的目标整体丢弃：现在排除那些像素，保留当前独立分割中剩下的可见材料；默认 LK 路径不受影响。实验路径与验证共用 `preclose_tracking.seed_current_target`。LK 可用 `PYRUA_PRECLOSE_SEEDING=1` 显式启用相同入口。

核对时发现验证代码起初误用了 `robot_pixels` 的默认 `between=True`，把开放指间空间也当作机器人；最终已与运行时对齐为 `scale=1., between=False`。即使如此，保守胶囊仍覆盖 SAM 目标的大部分。也试过用当前 SAM3 的 `robot gripper` 候选细化胶囊，但没有得到与几何区域重叠的有效候选，因此保留几何排除，不把“未检测到机器人”解释为空闲区域。此额外查询仅用于诊断，没有接入运行时。

最终冻结结果 `results/preclose-comparison.json`：

| 条件 | 当前关联 IoU | SAM 原始候选面积 | 排除机器人后面积 | 5×5 腐蚀后内部像素 | 跟踪器 |
|---|---:|---:|---:|---:|---|
| normal | 0.929 | 323 | 52 | 0 | 未调用，unknown |
| open_gripper_control | 0.946 | 327 | 53 | 0 | 未调用，unknown |
| release_during_lift | 0.930 | 322 | 53 | 0 | 未调用，unknown |

三段离线目标关联已打通，但没有足够可见内部区域。原运行时的 expected_region 遮挡覆盖检查和独立视角转移检查仍然保留，不能将共享选点模块的离线关联成功等同于完整在线入口通过。**这不是 LK / CoTracker3 新一轮精度对比，不能归因于任一跟踪器。** 没有降低 5 点要求、边界排除尺度或运动确认阈值；未运行完整 PoS 在线 A/B。下一轮应采腕部视角或改进夹爪的实际遮挡估计，先验证可选点覆盖，再比较跟踪器。

当前 SAM 候选、机器人区域、RGB 与哈希保存在本机 `outputs/cotracker-grasp/preclose-r5/`（远端 `outputs/preclose-cpu-r5/`），最终回放在本机 `outputs/cotracker-grasp/preclose-final/`。`replay_preclose.py` 逐像素核对分割缓存与短片段首帧一致，然后才做关联和选点；评分标签在感知返回之后加入报告。

1 卡当时由其他用户计算进程和导航任务占用，本轮没有申请 GPU 或叠加计算。CPU 实验只在当前进程里关闭上游 CUDA 位置编码预计算、将 decoder 坐标缓存分配到 CPU、跳过 CPU 不支持的 pin_memory；未修改共享 SAM3 源码、权重或网络计算结构。最初三次 CPU 兼容尝试失败并保留输出目录，没有把它们记作测量失败样本。真实 CPU 分割完成后三段各有 12 / 24 / 35 个目标候选，供最终冻结回放复用。

相关测试 **32 passed**，覆盖当前检测缺失时不得套用历史掩码、候选歧义拒绝、机器人/边界像素排除、保留剩余可见材料，以及无纹理区域不得凭空生成点。

## 同步腕部视角（第三轮）

已补采同一固定动作的三种受控条件，每帧同时保存头部、左腕、右腕 RGB，两个机械臂的实测关节与夹爪开度，以及三个相机的逐帧位姿和内参。移动腕部相机使用每帧位姿计算两种运动假设，不能复用首帧外参。头部继续作为同批数据对照。

物理 GPU 4 在既有授权范围内，经 UUID、进程属主和合作锁复查后使用；未叠加其他用户计算。首轮 r1 因多视角内参打包变量错误只生成了头部包，保留为基础设施失败，不计入结果；修正后采集 r2，并显式启用 `checkForHydraRenderComplete=1000`、`renderer/waitIdle=true`、`hydraEngine/waitIdle=true`，避免渲染滞后一帧。SSH 中途断线后先检查现有任务，后续使用持久日志保留作业，未重复运行同一输出目录。

三段有效多视角包分别为 37 / 34 / 42 帧（含接近上下文）。实际验证使用从预闭合开始的 13 / 10 / 18 帧。当前目标由原 SAM 掩码估计的公开三维表面投影提供先验，当前帧用同一 SAM3 权重重新分割；两种跟踪器共享同一个选定区域、角点、标定和最终运动判据。隐藏物体位姿只进入独立事后标签。

头部仍为 0 个内部角点；左腕在三段中均有 **60 个**内部角点；右腕的默认视角无法关联目标。预闭合时仅按“唯一关联成功后的可选点数量”选视角，三个条件都选左腕。选择不读取标签、未来图像或跟踪结果。

| 条件 / 真值 | LK（左腕） | CoTracker3（左腕） |
|---|---|---|
| normal / carried | unknown，剩 4 点 | confirmed，60 点持续可见 |
| open_gripper_control / stationary | stationary，剩 34 点 | stationary，60 点持续可见 |
| release_during_lift / dropped | unknown，剩 3 点 | unknown，60 点持续可见但不支持夹持 |

正常样本 CoTracker3 最后一帧的随夹爪运动投影误差中位数为 **0.79 px**，静止假设为 **151.98 px**；随动支持率 1.0。释放样本的末帧随动支持率为 0，所以没有将“仍能跟踪到物体”误解释为“仍被夹持”。但该结果只返回 unknown，尚未显式识别 dropped。

随后使用同一批同步观测，实际调用原生 `selected_motion` 入口（含当前目标关联、自动视角选择和原外观后备检查）回放，结果与表格一致。见 `results/wrist-native-r2.json`。这是原生验证入口回放，**不是完整 PoS 在线任务或成功率 A/B**。三段来自同一布局，每种条件只有一次；负例包含显式开夹爪干预，不能外推自然滑移检测或泛化成功率。

### 实验开关

```bash
export PYRUA_LIFT_TRACKER=cotracker3
export PYRUA_LIFT_VIEW=auto
export PYRUA_COTRACKER_CHECKPOINT=/absolute/path/to/scaled_online.pth
export PYRUA_COTRACKER_DEVICE=cuda
```

需启用已有 `interaction_perception`。`PYRUA_LIFT_VIEW=auto` 让采样钩子保留三路图像，并只基于预闭合帧决定使用哪个视角；没有可选视角时返回 unknown，不自动移动机械臂。显式指定 `camera` 时尊重调用者选择。仅设 `PYRUA_LIFT_TRACKER=lk` 且不设 auto 时，原默认 LK 行为保持不变。对照 LK 自动视角可设 `PYRUA_LIFT_TRACKER=lk` 和 `PYRUA_LIFT_VIEW=auto`。

### 结果和文件

- `results/wrist-comparison-r2.json`：逐条件、逐相机门控与跟踪诊断；`results/wrist-native-r2.json`：实际原生入口结果。
- `results/wrist-labels-r2.json`：独立物理标签；`results/wrist-protocol-r2.json`：输入包哈希和代码哈希。
- 本机 `outputs/cotracker-grasp/wrist-sim-r2/`：多视角原始包和真值；`outputs/cotracker-grasp/wrist-comparison-r2/`：分割、种子和选定视角短片段。
- 本机 `outputs/cotracker-grasp/wrist-previews-r2/`：三视角同步视频和截图。

相关检查 **38 passed**，覆盖逐帧相机位姿对齐、拒绝错位数据、视角选择仅使用预闭合证据、显式视角覆盖、三路图像缓冲复制、原默认路径兼容和既有运动判据。默认主流程未切换；当前结果支持继续做完整 PoS 对照，尚不支持合并为默认方案。

## PoS 在线专项（2026-12-02 至 12-03）

这轮从另一项正在演进的 PoS+OpenVL 工作目录复制并冻结当前 Python 源码，确认复制前后哈希一致，再叠加本分支的四个跟踪相关文件变更。两个版本用同一份冻结源码、相同模型 `qwen3.8-flash`、模型 seed 1700、评估 seed 0、300 秒预算及最多 36 轮。两者均开启自动预闭合视角；唯一后端开关分别为 LK 与 CoTracker3。保留 DINOv2、SAM3、运动判据和原 PoS 审核。环境同步渲染。每局经授权 GPU 清单、实时进程属主及合作锁准入。

每局启动时强制检查实际导入的 `lift_tracking.py` 来自指定冻结目录，包含自动视角入口；另存后端名称和模块 SHA256。早期 online-r1 曾因在父 Git 仓库中调用 `git apply` 静默跳过补丁，**该轮全部排除**，不能作为 CoTracker 结果。改用 POSIX `patch` 的 dry-run、实际应用和结果断言，并增加嵌套仓库回归测试。online-r2 的两个后端导入同一个补丁后模块，SHA256 为 `5de6dba6ddc1e155caf5599f759e1eb97aac51588155efca81e525f3d5acf2b4`。

### 标准起点，300 秒

这是模型自主定位、抓取、抬升约 6 cm、验证并结束的专项，不是完整堆叠或插入任务。木块布局 46，离线目标预先指定为 block_2；试管布局 0。每种任务仅一组配对，模型服务 seed 为尽力固定，无法保证完全确定性。

| 任务 | LK | CoTracker3 |
|---|---|---|
| 浅纹理木块 | 未闭合抬升，超时 | 正确抓起目标，抬升 59.33 mm；跟踪 confirmed；结束超时 |
| 白色橙帽试管 | 未完成可评分抬升，超时 | 未完成可评分抬升，超时 |

木块 CoTracker3 实际闭合一次。独立隐藏物理评分显示相对夹爪刚体漂移 **1.09 mm**。左腕 60/60 点持续可见，末帧随动误差 **0.60 px**、静止假设误差 **142.99 px**，跟踪部分耗时 **0.669 s**。这证明一次真实在线调用给出了正确确认。其余三局没有进入相应验证阶段，不能将整局差异归因于跟踪器。

模型在抬升后明确读到了跟踪确认，并在维护后的信念中记录木块由左手持有；随后又创建“必须从头部视角确认同一实例”的额外认识缺口，重新查找桌面物体并耗尽预算。没有执行 `finish`。因此物理抓取成功与完整确认后结束分开计分，不能把评分器的 `completed=true` 当作策略正常结束。

结果：`results/online-standard-r2.json`；完整冻结来源哈希：`results/online-source-r2.json`。原始日志、评分、模型消息及评价真值保存在本机 `outputs/cotracker-grasp/online-r2/`，未纳入 Git。

### 预抓取起点与结束诊断

online-r3 使用同一冻结运行时代码。两种后端在规划开始前共同执行两条既有公开接近指令，将张开的左夹爪移动到目标上方；不接触、不闭合、不读取目标隐藏位姿。更新初始任务卡为当前实测状态及当前 RGB。固定设置消耗 19 个原生步，记录为 fixture，事后评分在内存中前缀这两条命令以对齐物理真值，原策略日志不改写。专项结果与标准起点结果分开。

另设两个单后端诊断：online-r2 的 `budget600-seed-0` 延长总预算到 600 秒；online-r4 保持预抓取起点与 300 秒预算，只在任务文字中澄清“某个视角不可见不自动否定另一个视角的清晰证据”，仍要求原任务审核及显式 `finish`。它们用于诊断，不能混入 LK / CoTracker 效果对照。

复现实验准备、启动、导入证明和报告工具位于 `online/`。所有启动脚本使用独立输出目录，不修改共享源码、模型权重或其他运行任务。源码默认后端仍为 LK。

预抓取 online-r3 两局的物理评分均为成功：LK 抬升 54.29 mm，CoTracker 配置局抬升 59.37 mm。LK 60 个点最终全部失效，轨迹为 unknown，但原外观后备验证给出 overall confirmed；不能把该确认算作 LK 跟踪成功。CoTracker 配置局预闭合腕部关联 overlap=0.346，低于已有 0.40 门槛，未运行跟踪，外观后备验证同样 confirmed。两局均超时；见 `results/online-pregrasp-r3.json`。

online-r4 的相机语义说明局抬升 74.31 mm（模型选择了 75 mm 指令，偏离约 60 mm 目标），CoTracker3 确认 60 点，最终尝试 finish，但完成审核不可用后超时。它不支持“修改文字已经解决结束问题”的结论；见 `results/online-camera-scope-r4.json`。

标准起点的 600 秒诊断也确实抓起 block_2（抬升 54.34 mm、刚体漂移 1.23 mm、CoTracker3 60 点 confirmed），两次 finish 均未被最终接纳。早期审核返回 completion=satisfied，但原审核未批准；后续审核明确指出腕部抬升图未附带，当前头部图和像素统计不能确认持有身份；最后审核不可用并超时。原审核保持原样，未把模型 satisfied 字段单独当成通过。见 `results/online-budget600-r2.json`。

### 审核图像传递修正

600 秒诊断中，第 16 次辅助请求的完整公开输入证实：动作阶段未改变，已登记的 `obs-10-image-3` 左腕原图仍为 current_eligible，但该请求只附带了后续只读观察的 `obs-11-image-0` 头部图。图像只在 pending 列表内选择，会把此前展示过、仍有效的其他相机证据挤出下一次审核。

新增实验开关 `PYRUA_RETAIN_CAMERA_EVIDENCE=1`：在现有图片额度内，选择同一 motion_epoch、已登记为当前且来源为原相机帧的各相机最新图，再用 pending 图补足。默认关闭。它只重新发送已展示的 RGB，不新增观察、不修改时间或资格、不沿用新动作前的图、不改变模型判断或审核规则。用实际归档请求回放，原选择为头部一张，修正后为左腕与头部各一张，逐张 SHA256 核对通过；见 `results/online-delivery-replay.json`。这只是输入选择回放，不是模型判断改善的证明。

online-r5 从同一冻结源码及同一公开预抓取设置运行关闭/开启两局，两者均为 CoTracker3、600 秒、模型 seed 1700；分别记录实际加载的 PoS 模块、辅助模块哈希和开关状态。该实验与 LK / CoTracker3 准确率对照分开报告。


online-r5 最终结果如下。两局的冻结 Python 源码哈希表、任务指令、模型 seed、预算、轮数与 GPU 均逐项核对相同。API/model seed 不能保证执行轨迹完全一致；两局实际动作确实不同。

| 证据保留开关 | 物理抬升 / 刚体漂移 | 跟踪 | 策略结束 |
|---|---|---|---|
| 关闭 | 57.66 mm / 0.79 mm | 无可选视角，未调用 | 4 次 finish，最终超时 |
| 开启 | 62.53 mm / 0.85 mm | CoTracker3 60 点 confirmed，0.734 s | 7 次 finish，最终超时 |

关闭局的两个审核给出 completion=satisfied，但信念仍保留“精确量到约 6 cm”等缺口，原完成门控未批准。开启局仍对头部浅色方块与腕部持有物的身份关系存疑，随后审核因预算或响应不可用而降级。两局实际完成的 Sentinel 请求都使用了当轮 pending 图片，**开启局没有触发非 pending 图像的重新附带**，所以该在线组不能证明补图修正改善审核或结束。输入修正的直接证据来自失败请求 16（belief）与 17（Sentinel）的原始图像哈希回放：均可在四张额度内恢复当前左腕和头部两张图；见 `results/online-delivery-replay.json` 与 `results/online-delivery-sentinel-replay.json`。

开启组首个排队目录在二次 GPU 准入时遇到另一项实验，始终未启动策略，已 STOP 并排除。有效重试排在本聊天关闭组的 GPU 4 后面，未停止其他实验；两局实际均在 GPU 4 顺序完成。排队状态工具已区分 waiting_for_gpu 与 running，并将公共设置消耗的原生步计入总数。后续 fixture 卡也明确区分原生仿真步与图像历史索引，避免将设置消耗的 19 步误用作 robo.image 的历史索引；此文字修正没有改写已冻结的旧实验。

结果：`results/online-delivery-control-r5.json`、`results/online-delivery-retain-r5.json`；汇总 `results/online-summary.json`。10 局全部通过实际模块导入检查及事后有效性检查，**0 局正常结束**。不能把物理抓取成功率、跟踪确认与原 PoS 完成审核互相代替。CoTracker3 可继续作为实验后端，但当前证据不支持默认迁移或任务成功率收益；预闭合关联失败、跨视角实例判别及完成审核仍需分别解决，DINOv2 仍保留在原流程中。

最终相关检查 **77 passed**，包括原 PoS 语义、默认选择兼容、当前各相机图的再附带、历史/注释图不得提升为当前证据、两个辅助角色的实际附图 ID，以及报告不得将物理成功混为策略结束。完整原始大文件继续留在 outputs/，未写入版本库。

## 完成审核一致性修复（2026-12-03）

上一轮出现了三种不同的问题：当前腕部图没有再附带；Sentinel 判断 satisfied 却接受仍带未完成缺口的信念；TCP 上升量被混同为独立测得的物体高度。此次在实验开关 `PYRUA_COHERENT_COMPLETION=1` 下分别处理，原相机保留开关同时启用。

- 从已登记的工具报告生成 `completion_evidence`，将目标实例、原生步、夹爪状态、TCP 位移、随动/静止运动假设及对应附图来源交给 belief、repair 和 Sentinel。兼容外层报告收集与控制器已直接交付 `interaction_perception` 的两条路径。保留原时间、动作阶段和历史资格，不读取仿真物体真值。
- 紧凑报告中的 `tcp_lift_mm` 明确是机器人位移。只有同一物体与夹爪的稳定随动关系有证据支持时，才能结合 TCP 位移推断物体位移；点仍可见、holding 标志或 unknown 跟踪本身均不充分。相对位移与离桌面绝对高度分别解释。
- belief 和 Sentinel 使用同一证据合同：按照原任务的“约”解释目标，不新增精确等式、深度传感器或所有相机均可见的要求；真实冲突、错实例与未完成义务仍须保留。
- `completion=satisfied` 与非空缺口相冲突时，由宿主记录语义一致性错误，进入**既有的一次模型 repair + 独立 audit**。不会由宿主删除缺口、改写接受判断或自动证明成功。unknown/violated 配上空缺口同样要求模型修复。模型不可用或修复失败时仍不放行。
- 最终审核允许在原 round cap 内使用尚余容量，以容纳现有 repair 链；总辅助预算、回合上限和主策略预留仍由运行时限制。没有新增模型角色或无限重试。

这一轮验证配置为总预算 900 s、辅助总预算 180 s、单阶段 30 s、单轮 120 s、主策略预留 30 s，最多 36 轮。与上一轮 300/600 s 配置不同，属于功能验证，**不能作为只改变一个算法因素的成功率对照**。DINOv2、SAM3、预闭合关联门槛和运动确认阈值均未更改。

### 在线验证与输入接线

木块从共同的公开预抓取起点开始；试管从标准初始状态开始。任务均为一次抓取与短抬升后验证结束，不包含完整堆叠或插入。

较早的 r6b/r6c 版本已能正常结束木块任务，r6d 也完成试管专项。但检查模型实际请求后发现，控制器直接交付报告的路径没有进入共享测量列表；因此较早成功只证明完成审核逻辑可以工作，不能证明紧凑测量接线已生效。最终 r6g/r6h 加入原生报告提取兼容，并通过实际请求核对该接线。

| 验证 | 模型 seed | 结束 / 耗时 | 物理抬升 / 刚体漂移 | 备注 |
|---|---:|---|---|---|
| r6b 木块 | 1700 | success / 150.85 s | 62.47 mm / 1.08 mm | 早期合同；严格停止指标通过 |
| r6c 木块 | 1701 | success / 421.53 s | 59.31 mm / 0.71 mm | 实际触发矛盾修复，仍有多余观察；严格停止指标未通过 |
| r6d 试管 | 1700 | success / 232.36 s | 62.27 mm / 2.11 mm | 标准起点，tube1；严格停止指标通过 |
| r6g 最终木块 | 1700 | success / 159.23 s | 54.36 mm / 0.71 mm | 两个角色实际各收到同一条当前测量和四张图；严格停止指标通过 |
| r6h 最终木块 | 1701 | success / 252.30 s | 59.34 mm / 0.14 mm | 同一最终生产源码；两个角色均有当前测量，严格停止指标通过 |

所有成功均经过原 PoS 审核批准及实际 finish 回调，再由独立仿真物理评分核对；不是仅凭 tracker=confirmed。`correctly_confirmed_and_stopped` 比“最终物理验证正确且成功结束”更严格，因此 r6c 的额外观察问题单独保留，不把它算作严格停止通过。

结果文件：`results/online-completion-r6b.json`、`results/online-completion-repeat-r6c.json`、`results/online-completion-tube-r6d.json`、`results/online-completion-final-r6g.json`。较早 r6b 的两个角色共享测量列表为空；最终 r6g 的 `completion_input_delivery` 明确显示两者均有 `obs-6` 当前测量，证明没有只检查环境变量就宣称接线通过。

### 正负例的真实模型盲审核

使用已有同步原始 RGB、实测关节和公开动作，经过同一个 ProgressLite belief/repair/Sentinel/finish 流程。模型输入使用匿名 case ID，不读取条件标签或隐藏物体位姿。物理标签只在结束后的独立评分进程加载。公开采集指令为 7 cm，因此回放任务写“约 7 cm”；在线专项仍写原来的“约 6 cm”。

最终代码以模型 seed 1700、1701 各审核成功夹持、未抓起、中途释放三段片段。两次成功片段均批准、两次未抓起均拒绝；中途释放一次完成独立审核并拒绝，另一次返回错误工具格式、未进入有效审核。合计 **6 次尝试，5 次有效独立审核，5 次判断与物理标签一致，1 次协议无效**。无效响应不会计作正确拒绝。

见 `results/completion-audit-final-seed0.json` 与 `results/completion-audit-final-seed1.json`。开发早期的历史来源标记、动作记录打包错误及格式拒绝均保留原始目录，不混入最终结果。原始模型输入、响应、图片和事件保存在本机 `outputs/cotracker-grasp/completion-audit-final-*`。

这仍是同一木块布局、每个条件一段录像的审核回放，两个负例使用显式开夹爪/释放干预，不是自然失败、自然滑落或错实例测试；不能据此估计一般误确认率，也不能把回放算作在线策略成功。

### 启用与回退

```bash
export PYRUA_COHERENT_COMPLETION=1
export PYRUA_RETAIN_CAMERA_EVIDENCE=1
# CoTracker3、自动相机及本地权重仍按上文配置。
```

默认关闭这两项实验改动。取消 `PYRUA_COHERENT_COMPLETION` 恢复原审核输入及语义校验路径；取消相机保留开关恢复原 pending 选图。预闭合唯一关联不充分时仍返回 unknown，没有为提高通过率降低阈值。


最终源码的两个木块模型 seed 均通过 `physically_verified_finish` 与 `correctly_confirmed_and_stopped`，生产源码哈希表相同；它们不是两个布局。r6h 结果为 `results/online-completion-final-repeat-r6h.json`，本轮汇总为 `results/completion-summary.json`。最终相关回归检查 **92 passed**。

开发期间 r6 的补丁准备冲突在启动策略前被拒绝；r6e 在线部分只排队、未启动；r6f 因缺少规范化测量的接线验证而停止自有任务并保留日志。r6c 在准备替换前已经正常结束，按其实际完成记录保留，不因后续 STOP 文件改写结果。没有停止其他聊天或其他用户任务。

## 完整任务与跨任务扩展

full-tasks-r1 已完成 4 类原始完整任务、每类 2 布局、LK/CoTracker3 配对，共 16 局。所有物体从官方标准状态开始，不使用预抓取设置，也不把单次抓起算作完整成功。0 卡获授权后参与配对，实时准入守卫保持启用。

| 官方完整成功 / 局数 | LK | CoTracker3 |
|---|---:|---:|
| 三块堆叠 | 0/2 | 0/2 |
| 三支试管插入 | 0/2 | 0/2 |
| 全部杯子挂架 | 0/2 | 0/2 |
| 数字按钮及确认 | 0/2 | 0/2 |

CoTracker3 在堆叠布局 23 拿到 0.15 阶段分，完整成功仍为 false。堆叠的可评分抬升窗口中，LK 轨迹确认 1/3，CoTracker3 确认 2/2，另有 1 段 CoTracker3 实例关联无法评分；计入外观后备后 LK 为 2/3。其他任务未实际运行轨迹跟踪，不能将其差异归因于跟踪器。窗口来自不同动作、只有正例，不能推成通用准确率或自然失败假阳性率。

试管固定腕部原图中，原长描述分割返回零候选，保留颜色属性并去掉桌面位置后得到一个覆盖试管的掩码；挂杯腕部近景的三种提示均没有候选。跨任务迁移应先检查近景分割、接近扰动后的实例关联、接触位姿和多对象交接。现有控制器整局保留一个局部交互，16 局均只有 interaction_1，放置回执多次停在 release_unverified；尚无因果消融证明它解释全部失败。

本轮没有证明完整成功率提升。CoTracker3 继续保留为可选短抬升后端，DINOv2 保留；没有根据这些结果默认启用新后端。详细协议、原图探针、评分恢复记录、结果与限制见 [完整任务报告](full_tasks/README.md) 和 [结果汇总](results/full-task-study-summary.json)。16 个官方结果与 19 份生产源码副本均核对，评分及汇总测试 **6 passed**；队列和所属实验进程已结束。

这里的 LK 使用与 CoTracker3 相同的实验版交互控制器。原版 PoS + OpenVL 未参加这 16 局，历史上已在布局 0 完整堆叠并取得官方满分。若继续验证迁移，应以原版的成功配置为对照，并分别评估跟踪证据和新增动作门控。历史判分复核和新分支闭爪拒绝回执见 [完整任务报告](full_tasks/README.md)。
