# CoTracker3 抓取验证实验

最新状态：同步腕部实验已完成。左腕提供 60 个目标内部点，正常抓取中 CoTracker3 确认随动而 LK 为 unknown；两个受控负例均未误确认。原生验证入口回放复现同样结果；详见文末“同步腕部视角（第三轮）”。完整 PoS 在线 A/B 尚未执行。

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
