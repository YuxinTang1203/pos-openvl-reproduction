# 感知链路第二版：实现、开关与验证

当前结果以文末“感知专项修复与复测”为准；前半部分保留初版开发与验证记录。

基于 upstream main 16d71e80954abc987e3c03746d9e6e5256892b6c。
开发和检查在 SSH 主机 yuxin 完成。默认 fusion、原冻结交互配置均未启用新功能。
这是实验实现，不是已经通过官方任务评测的提分版本。

## 按顺序实现的五步

1. **观测记录与旁路诊断**：EvidenceLedger 保留实例、原生步号、观测种类、
   来源和内容，深复制、去重、限制容量。缓存按实例绑定和部件请求隔离。
   shadow 只增加离线事件，不向策略 prompt/context/动作返回报告注入新诊断。
2. **条件局部几何与跨帧身份**：标定 RGB 上的双向 SIFT 对应建立稀疏表面；
   记录法向、范围、误差及“捕获期间静止”等条件。RANSAC + SE(3) 配准
   区分平移与旋转；无法配准已建立的表面时不继续按纯 Z 平移复用。
   几何不足时初始原生抓取仍可用；旋转后重新筛选可达抓姿，不复用旧抓姿。
   IdentityWindow 累积 carried/stationary/wrong_object/support_co_motion 解释，
   冲突保留 unknown。基于实际材料特征的连续光流和标定多视角复核支撑是否移动。
3. **针对问题的观察选择**：身份歧义按候选空间位置的图像可区分性评分；
   相对几何按横向误差的图像敏感度评分，扣除移动代价。
   原生视角与新增视角共同排序；同方向无收益观察不再重复。
   此分数是工程效用近似，不是已校准的信息增益概率。
4. **时序估计与局部修正**：特征在 world 或 hand 坐标中融合；
   Joseph 协方差更新、重复观测不增加置信度、异常观测先拒绝，
   两个不同步号的一致新观测允许恢复真实场景变化。
   释放解除手坐标约束，滑移扩大误差；预测不改变最后观测时间。
   相对修正按信噪比调节增益、每步最多 10 mm；轴向运输继续由原规划器负责。
   几何测量不确定时不执行小于误差量级的修正。
5. **有序关系验证与 PoS 交付**：lift、align、释放后稳定、放下再重抓
   使用声明式关系顺序。只能由公开机器人状态和实际观测满足谓词，
   命令、预测和执行器文字不能证明完成。重抓距离来自物体材料的测量，
   不能只用 TCP 上升代替；支撑静止需要当前证据。
   正面反证撤回相关后续阶段，之后允许新证据恢复。
   完成局部关系后中断当前代码段并交付 perception_progress。
   原任务未完成时执行器审阅后调用 acknowledge_interaction() 继续；
   整任务完成仍由原 PoS finish 审核负责，不自动把局部完成当成整任务成功。

现有 contact_features/interaction_observation 的轴线、孔沿、支撑面测量继续使用，
本次没有从稀疏表面生成完整物体模型，也没有声称颜色或轮廓足以认证身份。
中心仍包含原抓取中心先验；SE(3) 只测量可见表面运动，输出明确保留该条件。

## 代码和配置

- source/src/pyrualean/perception_belief.py：账本、身份假设、视角效用、特征滤波、
  有界修正和关系监控。
- source/src/pyrualean/surface_geometry.py：标定表面与刚体配准。
- source/src/pyrualean/support_motion.py：世界静止/移动材料及物体位移复核。
- ablation_v17.py、interaction_loop.py、scene_adaptation.py：原管线安装与调用点。
- validation/perception-v2/config-{shadow,geometry,views,servo,relations}.json：
  逐步累积的五种配置。取消 perception_belief 字段恢复原路径。
- 新开关必须与 interaction_loop 配合；stage 有效值严格校验。
- 配置中的 OpenVL 路径是此远程 checkout 的生成路径；移动目录后重新生成或修改该字段。
- 原局部运行器新增 --perception-stage；不传该参数保持原实验行为。

已有配套环境准备完成后可运行：
PYTHONPATH=source/src python validation/interaction-recovery/run_local_loop.py \
  --out outputs/perception-v2-relations-new --case placement --repeats 3 \
  --perception-stage relations

这条命令仍要求官方 benchmark、模型端点、SAM3 服务和经准入的 GPU。
本轮没有运行它，不能把上述命令视为已经完成的任务验证。
每个阶段应与原配置在相同模型、布局、种子和预算下对照。

## 本轮实际验证

远程 Python：
/home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-mapanything-paired-20261119/.venv/bin/python

复用固定 OpenVL 源码和 pycocotools，通过独立 PYTHONPATH 接入；
没有修改共享环境中的已装包，没有运行新 GPU 作业或停止他人进程。

- final-check.log：179 项相关测试通过，含五配置的原生安装与 PoS context、
  倾斜表面 RGB 重建、SE(3) 配准、重复融合、异常恢复、支撑条件与局部停止。
- full-suite-with-deps.log：开发中一次扩大检查，1501 passed / 115 failed /
  4 skipped / 5 collection errors。
- upstream-full.log：原始 16d71e8 对照，1491 passed / 115 failed /
  4 skipped / 5 collection errors。
- regression-comparison.json：两边 115 个失败 test node ID 完全相同。
  原仓库还缺少若干实验脚本，完整 suite 不能称全绿。
  扩大检查早于最后集成测试添加，最终修改覆盖以 final-check.log 为准。
- rgb-replay.json：三个录制场景，共 18 个目标—视角组合，0 measured，
  18 unknown；没有足够的可靠稀疏表面对应。
  腕图只是对应搜索上下文，没有腕图实例标注。没有对象真值评分，
  没有机器人动作，没有模型调用；这不验证身份或接触成功。
- Python compileall 与 git diff --check 通过。

早期 baseline.log 使用了不存在的测试文件，未运行测试；step1.log 和 step5.log
记录了补齐导入路径前的依赖失败；integration-final.log 记录了测试路径表达式
的开发错误，随后 install-check.log 与 final-check.log 已通过。所有记录保留。

## 尚未解决的性能与适用范围

当前经典纹理后端对小物体、无纹理物体、大视角差和严重遮挡的覆盖率不足，
真实录制回放全部弃权，不能声称实现已经改善实际任务。
稀疏材料跟踪在遮挡后可能丢失，不能把跟到的遮挡物认证为原对象；
必须同时满足原身份验证及多视角几何约束。
误差模型使用近似协方差和固定门限，没有经过真实标注数据的覆盖率校准。
主动视角代价仍是几何近似，尚无真实闭环信息收益对照。
相对修正没有力觉；完全不可见的接触状态保持未确认。
有限关系模板还需要更多目标类型及长任务验证，不能把它称为任意任务验证器。

建议下一轮先补近距离、有共同可见表面的冻结 RGB 对照，并测试可选的学习对应后端，
再做同配置局部任务评测；不要直接把 relations 配置替换默认配置。

## 感知专项修复与复测（2026-11-30，当前结果）

用户将范围收回感知；没有完成或续跑完整任务实验。两条准备中的官方对照
均在 policy server 的 conda 启动阶段退出，没有进入 episode。保留启动日志，
不计作策略失败或成功。MuJoCo 的开发性组件探针也没有通过验收，不将其作为
RoboDojo 任务证据；脚本和失败记录保存在 outputs，不属于本次感知验收。

本轮针对之前“18 组全部 unknown”继续定位、修改及复测，修改包括：

- 输出特征点、匹配、三角化各阶段的拒绝原因，修正把 1～5 个合格点整体丢弃的问题。
  partial 明确没有足够的表面法向/刚体姿态支持，不能冒充完整物体或接触位姿。
- 增加标定射线搜索、平面图像块变换、双向复核的经典稀疏匹配。
- 增加可选 MASt3R 对应后端，使用现有本地权重和原始标定三角化。
  仅在经典表面支持不足时请求，设置单 episode 调用上限；缺权重或模型失败
  保留经典诊断，不把失败转换成确定坐标。未使用模型的预测三维点。
- 每个候选同时要求两视图 SAM3 实例掩码支持，排除竞争实例；学习对应还必须
  得到局部图像纹理支持。明显从不透明平面两侧观察的匹配不能认证同一材料面。
- 公开桌面高度作为调用方显式传入的下界，过滤桌面以下的伪三维点。
  通用 reconstruct 默认没有这个边界，不把桌面先验硬编码为任意场景真值。
- 修正可选 matcher 被局部 OpenCV BFMatcher 覆盖的接线错误。
- 保留观测时实际对应的原图像素作为跟踪锚点，避免重投影舍入使边界点丢失。
- 跟踪器消费原执行过程中已经提供的 RGB 帧，减少只看动作结束帧造成的跳跃；
  不增加机器人动作或语言模型调用，辅助回调失败不截断正在执行的原动作。
- 补齐局部 lift 的显式距离条件以及审阅后的下一交互绑定入口；这部分只有软件
  验证，本轮不以它声称完整任务能力。

当前实际证据：

| 检查 | 实际结果 | 能支持的结论 |
| --- | --- | --- |
| 相关回归 | 182 passed | 安装、控制流、几何及失败分支的软件检查 |
| 同一批冻结 RGB＋SAM3 候选，36 组 | 原版 0 measured / 0 partial / 36 unknown；经典补充 0 / 2 / 34；学习补充经纹理和物理过滤后 1 / 2 / 33 | 增加少量有支持的几何覆盖；不是身份真值准确率或任务成功率 |
| 当前生产 reconstruct＋真实 GPU 模型调用 | 剪刀双视图得到 7 个支持点，一次实际模型推理 | 实际模型与生产代码接线可运行，不仅是 mock 或缓存测试 |
| 原始 RGB＋合成遮挡/恢复 | static → unknown → unknown → static；错误场景图像为 unknown | 此单例的遮挡弃权、恢复和错误图像拒绝 |
| 固定相机候选评分 | 左腕不可观测而被排除，右腕得分高于头部 | 此单例的观察选择与图像可见性一致，不是主动移动成功率 |
| 已知平面图像变换，3 正例＋3 空白负例 | 三正例测量成立、三空白负例弃权；正例中位误差约 0.19～0.27 mm | 合成几何/像素坐标与三角化检查；不能当成真实物体毫米精度 |

中间一次未加纹理检查的学习对应产生了 4 个 measured 包。本轮没有把这个
较高覆盖率当作最终收益：复核发现正反材料面混淆和桌面以下假点，最终收紧后
保留上表的 1 measured / 2 partial。所有中间结果在 outputs 保留。

正式结果文件：
- validation/perception-v2/perception-comparison.json
- validation/perception-v2/tracking-replay-summary.json
- validation/perception-v2/metric-sanity-summary.json
- validation/perception-v2/live-model-summary.json
- validation/perception-v2/validation-summary.json
- validation/perception-v2/perception-final-tests-r4.log（原始日志在此服务器保留）

新增 config-geometry-learned.json 等四个配置显式启用现有学习对应后端；
经典版本和原默认配置仍保留。实际模型端点没有收到 agent/任务请求，
GPU 0/4 仅用于只读的感知模型推理。没有机器人动作，没有运行完整任务评分。

真实物体的坐标误差、同外观实例的错配率、新布局泛化仍未测得。当前材料纹理
要求也会拒绝一些真实的无纹理/反光表面，需要后续针对性感知数据检验；
不能仅为了覆盖率减少拒绝条件。
