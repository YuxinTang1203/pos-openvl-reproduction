# SAM 3 first-grasp ablation

Enable `"sam3_grasp": true` in the existing `v17_ablation` fusion config for the native RGB-only RoboDojo adapter. After grounding in the current head camera, use the selected OpenVL binding directly.

```python
receipt = robo.grasp_candidate(binding_id, candidate_number, arm="right")
print(receipt)
```

A confirmed receipt means the short lift moved the selected instance with the gripper. A wrist failure ends before closure. `stationary` and `unknown` require inspection. The tool leaves the gripper and arm where the trial ended. The caller decides whether to continue transport.

The evaluator runs the same first-grasp skill at a fixed 40 mm commanded lift distance in four variants.

| Variant | Source geometry | Wrist before closure | Lift receipt |
| --- | --- | --- | --- |
| baseline | Original SAM 3 text locate | | |
| bound | Geometry from the nominated SAM 3 mask | | |
| wrist | Same bound mask | Yes | |
| verified | Same bound mask | Yes | Yes |

For `general_pickup`, target text comes from the public task instruction. For `stack_blocks`, the benchmark nominates the leftmost block in the head image as the first object. The policy uses RGB and robot state. The scorer derives the intended block from projected simulator bounding-box centers and includes all rigid distractors when scoring a wrong grasp. The controller stops after the first short lift and reports first-grasp outcomes.

Simulator scoring requires at least 25 mm upward rigid-object motion, agreement with TCP displacement within 22 mm, and a final object root within 110 mm of the TCP. First-grasp success requires the intended object alone. A wrong grasp means a different rigid object followed the gripper. The report includes no-closure counts and wrong grasps per layout and per closure. The short-lift verification runs after the first close. Its contribution is the confirmation and false-confirmation counts. Only layouts with all four runs and matching initial object positions within 5 mm are aggregated.

From the reproduction repository root, run with a free, allocated GPU.

```bash
SAM3_GRASP_GPU_UUID=GPU-... bash validation/sam3-grasp/run.sh
```

The default layouts are 23 and 41 for both tasks. Set `SAM3_GRASP_LAYOUTS` to a space-separated layout list to expand the panel. Set `SAM3_GRASP_OUT` to a fresh directory after changing controller code, evaluator thresholds, or checkpoints. Existing JSON results in a directory are reused. The local SAM 3 service, native motion, and simulator reset code are shared across variants.
