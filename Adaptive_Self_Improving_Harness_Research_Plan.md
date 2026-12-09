# Adaptive Self-Improving Harness for Embodied Coding Agents

**面向具身 Coding Agent 的自适应、自进化与高效执行 Harness**

> 初步研究方案 · 基于 PyRUA + PoS + GAPH
>
> 研究定位：A、B 为核心研究方向，C 为底层运行时优化。以 GAPH 完成并验证有效为前提，不要求立即实现全部模块。

## 1. 研究背景与目标

当前 PyRUA + PoS + GAPH 通过语义感知、几何推理、主动观测和抓取候选生成，提供具身 Coding Agent 的感知与操作基础。后续研究不再以增加感知模型为主，而是进一步优化 Harness 的决策机制、程序质量及执行效率。

主要研究目标：

- **Efficiency（效率）**：减少 LLM 调用、Token 消耗、重复计算和整局执行时延。
- **Effectiveness（有效性）**：提高任务成功率和失败恢复率。
- **Generalization（泛化性）**：提高未见物体、场景、任务上的成功率。
- **Adaptability（适应性）**：面对环境变化、物理扰动和未知失败时自主调整。

保持一个主 Coding Agent + 一个 Harness 的架构，原则上冻结基础模型，不额外引入在线大型模型。首先尝试规则、轻量价值模型及程序级优化，再根据实验决定是否需要强化学习。

## 2. 整体架构

```mermaid
flowchart TD
    T[Task Instruction] --> CA[Coding Agent: PyRUA + PoS]
    CA --> A[Module A: Causal Metareasoning]
    A -->|Observe / Act| G[GAPH: Adaptive Perception and Task Geometry]
    A -->|Think / Repair| CA
    A -->|Verify / Repair| B[Module B: Property-driven Program Evolution]
    B -->|Verified program / Counterexample| CA
    G --> C[Module C: Speculative and Incremental Runtime]
    CA --> C
    B --> C
    C --> E[Robot Environment]
    E -->|Execution feedback| S[Shared State and Trajectory Evidence]
    S --> A
    S --> G
    S --> O[Offline Self-Improvement]
    O -->|Counterfactual value learning| A
    O -->|Property tests and validated programs| B
```

| 模块 | 职责 | 研究定位 |
|---|---|---|
| GAPH | OpenVL + SAM3、HexaShell、RoMa、ObjectState、Grasp Pose List、Online/Offline AGP | 感知基座 |
| A：Causal Metareasoning | 决定何时感知、推理、验证、修复、执行或停止 | 核心创新 |
| B：Property-driven Program Evolution | 利用物理性质和反例验证、修复及改进程序 | 核心创新 |
| C：Speculative & Incremental Runtime | 减少等待、重复计算和无效执行 | 系统效率贡献 |

## 3. Module A：Causal Metareasoning

### 3.1 核心思想

**反事实学习驱动的自适应计算与执行决策。**

目前 Harness 主要依靠人工规则或 LLM 自身判断，决定何时调用 RoMa、AGP、重新观测、验证结果及修复代码。不同决策在不同物理状态下的实际收益和成本并不明确。

通过同一决策状态下的反事实干预实验，学习不同元动作对后续任务成功率、执行风险和成本的影响，进而优化 Harness 的在线决策。

### 3.2 借鉴与迁移工作

| 参考工作 | 借鉴内容 |
|---|---|
| [Learning Robot Metareasoning](https://arxiv.org/abs/2610.23662) | 动态计算预算、机器人元决策 |
| [Measure Then Revise](https://arxiv.org/abs/2611.39968) | 根据实际计算成本优化 Harness Router |
| [Causal Agent Replay](https://arxiv.org/abs/2606.08275) | 反事实干预与失败归因 |
| [AgentRx](https://github.com/microsoft/AgentRx) | 轨迹记录、约束验证、关键失败定位 |
| [Fly-by-Code](https://arxiv.org/abs/2610.12549) | 主动视觉和物理诊断程序 |
| [Metareasoning for Planning Under Uncertainty](https://ijcai.org/proceedings/2015/229) | 计算价值（Value of Computation）理论 |

### 3.3 开发功能与模块设计

| 子模块 | 功能 |
|---|---|
| Trajectory Recorder | 记录观测、感知结果、程序、机器人动作、反馈及成本 |
| State Encoder | 编码任务进度、几何不确定性、抓取候选、程序状态、失败历史与剩余预算 |
| Counterfactual Replay | 恢复同一物理与程序状态，比较不同元动作的实际效果 |
| Failure Attribution | 通过干预证据区分感知、抓取、程序和运动执行问题 |
| Meta-action Value Estimator | 估计各类决策的长期任务收益、风险与成本 |
| Metareasoning Router | 选择当前最有价值且符合预算约束的元动作 |

元动作包括：Observe（感知/补拍/AGP）、Think（代码生成）、Verify（验证/诊断）、Repair（局部修复）、Act（继续执行）、Stop（结束或放弃）。

离线流程：轨迹采集 → 状态恢复 → 不同元动作干预 → 比较任务结果与成本 → 学习价值模型。

在线流程：读取状态 → 估计元动作价值 → 选择决策 → 调用现有工具或 Coding Agent → 根据反馈更新状态。

可采用如下初步决策目标：

$$Q(s,m)=\mathbb{E}[R_{task}\mid s,m]-\lambda_t C_t-\lambda_l C_l-\lambda_p C_p$$

其中 $s$ 为决策状态，$m$ 为元动作；$C_t$、$C_l$、$C_p$ 分别表示时间、模型计算和物理交互成本。

第一版可使用 GBDT、轻量神经网络或自动优化的 Python Router。根据数据量、长期决策收益和实验结果，再考虑 PPO 等强化学习方法。

**潜在创新：** 使用物理反事实实验学习异构元动作的边际价值，而不是仅依赖人工规则、LLM 反思或任务终止奖励。

## 4. Module B：Property-driven Program Evolution

### 4.1 核心思想

**物理性质与反例驱动的程序自进化。**

当前 Coding Agent 可能将某次碰巧成功的控制程序保存为可复用经验，但其中仍存在硬编码位置、固定抓取高度、相机索引依赖等缺陷。

利用变形测试（Metamorphic Testing）和反例引导的程序综合/修复（CEGIS-inspired Repair），主动发现感知与控制程序的潜在错误，而不必等待真实任务失败。

### 4.2 借鉴与迁移工作

| 参考工作 | 借鉴内容 |
|---|---|
| [Metamorphic Testing of VLA-Enabled Robots](https://conf.researchr.org/details/icst-2026/icst-2026-research/33/Metamorphic-Testing-of-Vision-Language-Action-Enabled-Robots) | 机器人变形测试与行为一致性检查 |
| [CEGIS](https://people.csail.mit.edu/asolar/SynthesisCourse2020/Lecture10.htm) | 反例引导的程序综合与迭代修复 |
| [Agentic Geometric Perception](https://arxiv.org/abs/2612.06322) | 自主生成、执行和修正几何推理程序 |
| [ASPIRE](https://research.nvidia.com/labs/gear/aspire/) | 程序迭代修复、物理执行反馈及经验积累 |
| [Program Synthesis by Sketching](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-176.html) | 约束与反例驱动的程序生成 |

### 4.3 开发功能与模块设计

| 子模块 | 功能 |
|---|---|
| Property Library | 定义带适用条件的物理、几何和任务性质 |
| Metamorphic Test Generator | 自动构造合法的输入或场景变换 |
| Property Verifier | 检查程序输出是否符合预期的性质与约束 |
| Counterexample Generator | 保存违反性质的输入、结果和证据 |
| Program Fault Localization | 定位与反例相关的函数、变量及代码片段 |
| Program Repair | 复用主 Coding Agent 局部修复感知和控制程序 |
| Program Evolution Library | 保存通过独立测试的程序版本、适用条件和历史反例 |

典型测试关系：

| 变换 | 验证内容 |
|---|---|
| 坐标系变换 | 几何输出满足一致的坐标变换关系 |
| 物体位置、姿态变化 | 目标几何和可行抓取候选相应更新 |
| 相机输入顺序变化 | 在输入等价且对应标定正确时，结果基本一致 |
| 桌面高度变化 | 抓取高度正确依赖支撑平面，而非固定常数 |
| 物体尺寸变化 | 在可抓取范围内，候选宽度与接触几何合理变化 |
| 无关物体变化 | 目标实例绑定保持合理稳定 |

程序生成 → 自动构造测试 → 性质验证 → 提取反例 → 定位并修复代码 → 历史反例回归及独立验证 → 保存程序。

离线阶段进行充分测试与进化；在线阶段只进行轻量验证，必要时触发有限预算的修复。变形关系必须具有明确适用条件，不能将合理的策略变化判为错误。通过测试也不等于获得完整的形式化正确性保证。

**潜在创新：** 将普通失败驱动的 RSI 扩展为物理性质驱动的程序改进，充分利用 CaP/RUA 程序可读、可修改、可重执行的优势。

## 5. Module C：Speculative & Incremental Runtime

### 5.1 核心思想

**物理状态感知的推测式执行与增量计算。**

通过减少感知、代码生成、几何计算、规划及动作之间的串行等待，以及物体状态变化后不必要的全量重新计算，降低整局时延。

### 5.2 借鉴与迁移工作

| 参考工作 | 借鉴内容 |
|---|---|
| [TomasuLLM](https://arxiv.org/abs/2609.38201) | 工具乱序执行、依赖追踪和验证提交 |
| [PASTE](https://www.microsoft.com/en-us/research/publication/act-while-thinking-accelerating-llm-agents-via-pattern-aware-speculative-tool-execution/) | 推测式工具调用、计算重叠 |
| [Adapton](https://doi.org/10.1145/2666356.2594324) | 按需增量计算与依赖失效传播 |
| [ACAP](https://arxiv.org/abs/2611.31205) | 异步机器人推理与执行 |
| [LOGIV](https://arxiv.org/abs/2610.40016) | 物理条件依赖和局部修复 |

### 5.3 开发功能与模块设计

| 子模块 | 功能 |
|---|---|
| Runtime Profiler | 分析 API 等待、感知、代码生成、工具、控制及验证耗时 |
| Physical Dependency Graph | 跟踪观测、ObjectState 版本、几何结果、程序及规划之间的依赖 |
| Incremental Computing | 状态变化后仅重新计算失效且需要的结果 |
| Async Tool Executor | 并发运行相互独立、无冲突的工具 |
| Speculative Executor | 提前计算潜在后续的几何、轨迹或程序结果 |
| Validated Commit | 提交前核验物理状态与依赖版本，拒绝过期结果 |

例如，机器人抓取物体 A 时，提前计算容器 B 的放置几何和候选后续轨迹；抓取完成后验证物体与环境状态，再决定复用、修正或丢弃提前计算的结果。

优先实现耗时分析、状态版本管理、缓存失效与增量计算，再实现异步及推测计算。推测式代码生成必须根据关键路径、实际命中率和额外 Token 成本决定是否开启。

**关键约束：** 只允许隔离的无物理副作用计算进行推测执行；机器人动作必须通过验证后提交，不能将真实物理动作视为可任意回滚的事务。

**潜在系统贡献：** 在单 Coding Agent 架构下，将物理依赖追踪与推测式、增量式程序执行结合，减少重复计算和等待，同时保持执行正确性。

## 6. 模块协同与职责边界

- GAPH 提供统一物体状态、感知证据和任务几何，不新增第二套 ObjectState。
- A 负责决定何时调用 GAPH、主 Coding Agent 或 B，不接管底层机器人控制。
- B 负责程序性质验证和反例修复，不重复实现 A 的决策策略。
- C 提供共享执行、依赖追踪、缓存和耗时记录能力，不决定任务语义。
- A 可以决定是否值得触发 B 的额外验证；C 降低验证、感知及程序修复的等待开销。

各模块应可单独启停，复用现有 PyRUA 程序执行接口及主 Agent，不维护独立的多 Agent 调度体系。

## 7. 开发阶段

| 阶段 | 开发内容 |
|---|---|
| Stage 1 | 完成并验证 GAPH，冻结可复现基线 |
| Stage 2 | 建立共享轨迹、耗时记录、状态版本管理、依赖追踪及基础增量计算 |
| Stage 3 | 验证反事实重放可行性，采集元决策数据并开发 A |
| Stage 4 | 建立物理性质库、变形测试及反例修复闭环，开发 B |
| Stage 5 | 基于实际关键路径完善 C 的异步和推测式计算 |
| Stage 6 | 完整闭环对照、消融、泛化及扰动评测 |

先进行小规模诊断实验，再开展完整开发。若仿真不支持中间状态恢复，应使用经过一致性验证的重放方案；若无法实现可靠重放，不应将不同状态下的独立试验当作严格反事实实验。

## 8. 初步实验设计

| 实验组 | 配置 |
|---|---|
| M0 | 原版 PyRUA |
| M1 | PyRUA + PoS + GAPH |
| M2 | M1 + A |
| M3 | M1 + B |
| M4 | M1 + C |
| M5 | M1 + A + B |
| M6 | M1 + A + B + C |

必要时增加 M1 + A + C、M1 + B + C，以及保持 PoS 一致的对照组，避免将 PoS 的收益误归因于其他模块。

优先在 RoboDojo 上验证，后续根据实际适配条件考虑 LIBERO-Pro 和真机。统一基础模型、任务、Seed、工具权限及在线预算。训练/开发与测试场景分离，仿真真值仅用于离线诊断或受控干预，不提供给正式在线方法。

| 目标 | 评测指标 |
|---|---|
| 效率 | 整局耗时、LLM 调用次数、Token、超时率、重复计算比例 |
| 成功率 | Task Success Rate、Grasp Success Rate、Recovery Success Rate |
| 泛化性 | 未见物体、场景、任务及基础模型上的表现 |
| 适应性 | 扰动后恢复率、适应耗时、程序修复及额外交互次数 |
| 综合 | Success–Cost Pareto Frontier |

统计成功、失败与超时任务的实际成本；离线学习、搜索和测试开销单独报告。C 额外统计推测命中率、失效重算成本与关键路径变化。

## 9. 预期贡献及研究边界

1. **Causal Metareasoning：** 通过物理反事实数据学习感知、推理、验证与执行的决策价值，提高成功率与资源利用效率。
2. **Property-driven Program Evolution：** 通过物理性质与反例改进感知和控制程序，提高可靠性、泛化性和适应性。
3. **Speculative & Incremental Runtime：** 通过物理依赖追踪、增量计算及验证提交降低运行时延。

A、B 是主要研究贡献，C 是支撑整体系统的效率机制。是否将 C 作为独立论文贡献，应由实测加速、系统正确性及与现有工作的差异决定。

**最终研究问题：** 如何让具身 Coding Agent 自主决定何时思考与行动，持续改进自己生成的程序，并以更低的计算与执行成本适应不同物理环境？

> 说明：本文是初步研究设计，并非源码实施规格。参考工作与链接沿用此前讨论，未在本次文档整理中重新逐篇核对；正式立项及投稿前需核验论文版本、发表状态、全文机制与 CaP/RUA 领域的近邻工作。上述创新属于待实验验证的研究假设，尚不能声称首创或保证性能提升。具体接口应以 GAPH 完成后的实际代码为准。
