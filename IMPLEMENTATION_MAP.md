# GAPH v3 接入映射

基线是 `codex/perception-transfer-study` 的 `0f8a3609d7cd8a0100b1981373ebdabdf32766d9`。检出已有未提交的 HexaShell 抓取及夹爪间隙修改。新模式复用这些改动，旧配置继续使用原调用栈。

| 职责 | 实际入口与接入点 |
| --- | --- |
| 实例选择、源掩码 | `openvl_routed.py` 的 OpenVL adapter 接收 `HexaShellPerception.segmenter`。`robodojo_tools.locate_mask` 校验源步、RGB 哈希和全尺寸 COCO 掩码。`HexaShellPerception.locate` 调用 `Scene.register`，跨相机匹配由 `Scene.measure` 管理。 |
| 主几何与相机 | `hosts/hexashell_perception.py` 的 `_measure` 返回中心、长宽高、支撑面、视角和上游启发式误差。使用上游关联后留下的全尺寸掩码及同帧相机外参。RGB 模式没有深度。 |
| 状态 | `object_state.ObjectState` 已被原生 `InstanceGeometry` 使用。Adaptive 把实例版本、附件状态、关联夹爪和观测写入同一类的记录，用 HexaShell 上游 ID 作为键。主测量和局部几何提交时复核实例、观测步与场景依赖。 |
| 局部几何 | `roma_correspondence.RoMaMatcher` 与 `visible_correspondence.measure_visible_feature` 处理关联后的 RGB、掩码和 `robodojo_sight.View`，包括双向匹配和有标定的三角化。 |
| 候选与预检 | `hexashell_grasp._prepare`、`robodojo_tools.preview_grasp_path`、`grasp_clearance.GraspClearance` 复用同一套 X5 夹爪、桌面、TCP 和运动规划器。预算内未预检的几何候选处于 `NEEDS_NATIVE_PRECHECK`。 `AdaptivePerception.validate_candidate` 对具体 ID 重查原生预抓、下探和观测空间间隙，确认状态版本与机器人步数后才更新为 `READY`。已知失败与证据不足分别记录为 `REJECTED` 和 `DIAGNOSTIC_ONLY`。 |
| 运动、PoS 和验证 | `ablation_v17.build_harness` 注册 Python 工具。`_robot.Robot._stateful` 运行原语并记入 ledger。试抬沿用 `sam3_grasp.verify_bound_short_lift` 的实例轮廓比较。 |
| 实验 | `scripts/configure.py` 生成 fusion 配置。`validation/hexashell/replay.py` 读取 18 个固定目标并核验输入哈希，`validation/perception-loop/run_checks.py` 是仓库现有专项入口。 |
| 统一调度 | `adaptive_perception.py` 的 `AdaptivePerception.current` 校验实例与状态版本，`task_geometry` 按操作返回所需字段及实例依赖，`proposals` 调用路径预检并判断低余量的粗候选是否需要补几何，`escalate` 处理视点或程序回退。L2 续接绑定原操作和原字段请求。新操作或参考实例变化不会接管旧请求，同一实例仍共用预算。 |
| 程序反馈 | `ablation_v17.build_harness` 将 GAPH 接入原 fusion。`adaptive_perception.install` 使用现有 Python globals 和 PoS `after_tool`。`openai_runtime.run_openai_agent` 用现有 planner 请求延续同一会话，记录并限制几何续接的调用时间。 |
| 图程序 | `geometry_program.parse_program` 只接受声明的节点和前序依赖。`run_program` 执行有界点集和条件图。`validate_output` 从工具产生的点重算结果。匹配点由 `verify_correspondences` 从原图像素和相机参数重新三角化。`request_view_unless` 只报告经校验仍存在的观测缺口，`AdaptivePerception.suggest_view` 仍负责预算与可达性。 |
| 接触恢复 | `AdaptivePerception.grasp_motion` 记录实际空夹，`verify` 记录短抬后的失持。两者都绑定原候选及实例。显式松爪后，`proposals` 或 Python 工具反馈续跑最近失败。补拍票据保持原恢复请求，刷新后立即续跑。经独立验证的接触区或闭合轴可以进入 L1/L2 的替代候选，原生预检仍约束执行。 |
| 离线冻结 | `validation/perception-loop/gaph_discovery.py` 通过现有流式模型传输合成实际图程序。开发反馈和独立验证按场景分组，`gaph-registry.json` 保存验证通过的程序和哈希。 |
| Oracle 隔离 | `validation/failure-replay/gaph_oracle.py` 在评测进程中使用 RoboDojo 场景管理器获取诊断位置和包围体。生产 provider 和在线程序没有这个入口。 |

几何使用 RoboDojo world 坐标和米。相机是 camera-to-world，光轴为局部 −Z，局部 +Y 向上。像素匹配使用行、列，上游 SAM3 使用列、行。原生抓取点与运动工具的 TCP 相同，旋转取自 `robodojo_kinematics.orientation` 的 pitch/yaw/roll（度）。工具局部 +X 为 approach，+Y 为双指闭合轴。预抓取沿 −X 移动既有 `PREGRASP_M`，不重复添加 TCP 偏移。

可观测路径预检使用公开桌面、原生关节规划以及已测场景的近似几何。局部 RoMa 点只表示可见表面。HexaShell 的误差字段未经校准。实际限制与测量见 `ADAPTIVE_PERCEPTION_RESULTS.md`。

主要入口在 `adaptive_perception.AdaptivePerception` 的 `task_geometry`、`proposals`、`run_geometry_program`、`validate_candidate` 和 `grasp_motion`。`geometry_program.validate_output` 执行独立校验，`openai_runtime.run_openai_agent` 延续主会话。专项用例在 `source/tests/test_gaph.py`。
