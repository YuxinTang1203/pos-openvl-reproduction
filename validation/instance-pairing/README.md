# Head-to-wrist mug instance pairing

This evaluation uses synchronized RoboDojo head and right-wrist views in MuJoCo. Sixteen static layouts contain two identical upright mugs. Each has a clean render and a render with an opaque blocker placed between the wrist camera and one mug base. For clean views with two wrist candidates, the evaluation also drops each candidate in turn while retaining the RGB image and the other candidate's label. All methods receive the same candidate masks in each case. They receive no instructions for selecting a mug, simulator IDs, or simulator depth.

SAM3 segments `mug` once per render and camera. Candidate preparation takes up to two nonempty masks in descending confidence order after suppressing mask IoU above 0.55. Candidate IDs are permuted independently by view with fixed seeds.

- **Left-to-right** sorts mask median pixel columns in each view and pairs in order until either list runs out.
- **Molmo2-ER** sees the two RGB images with exactly the supplied candidate masks outlined and independently numbered. The local checkpoint at revision `dab22564403d2607855bb1fffb0721285b445081` runs with NF4 weights, BF16 compute, and greedy decoding. It returns a partial one-to-one association. Omitted labels and explicit nulls are scored as unmatched. Invalid JSON, unknown labels, and repeated labels invalidate the response. The report records these separately.
- **Table projection** reuses the static grounding mask-bottom estimator to intersect public camera rays with the known horizontal table. It chooses a one-to-one assignment allowing unmatched candidates. A pair within 75 mm gains a score equal to 75 mm minus its distance. A selected pair is accepted if the best assignment excluding that pair scores at least 20 mm worse. The run uses one setting for all cases.

Each head candidate is assigned a simulator instance for scoring when that instance occupies more than half of its mask. The same rule applies to wrist candidates. A pair is correct when both masks resolve to the same physical instance, wrong when it is emitted without a valid agreement, and unmatched when none is emitted. A case with no head masks contributes zero head candidates and is recorded separately. In an injected or natural wrist miss, unmatched is the correct behavior for the missing instance. For the cup-base subgroup, wrist visibility of pixels on the same mug within 12 mm of the tabletop must fall to at most one tenth of the clean count, from at least five pixels. The mug must still be visible. The subgroup with a remaining wrist candidate isolates association under occlusion from detector failure. The natural wrist-miss subgroup may overlap with base occlusion.

## First-round results

The run evaluated 62 cases across 16 layouts, with 120 head candidates to score. Two blocker cases had no head candidate. Values below are counts in the order **correct / wrong / unmatched**. Rows overlap.

| Cohort | Head candidates | Left-to-right | Molmo2-ER | Table projection |
| --- | ---: | ---: | ---: | ---: |
| Clean, base visible, wrist candidate present | 30 | 20 / 10 / 0 | 30 / 0 / 0 | 30 / 0 / 0 |
| Clean, left-to-right order reversed | 10 | 0 / 10 / 0 | 10 / 0 / 0 | 10 / 0 / 0 |
| Wrist base occluded | 14 | 6 / 4 / 4 | 10 / 0 / 4 | 0 / 0 / 14 |
| Wrist base occluded, wrist candidate present | 10 | 6 / 4 / 0 | 10 / 0 / 0 | 0 / 0 / 10 |
| Injected wrist miss, missing instance only | 30 | 0 / 15 / 15 | 0 / 14 / 16 | 0 / 0 / 30 |
| Injected wrist miss, retained instance only | 30 | 15 / 0 / 15 | 14 / 0 / 16 | 30 / 0 / 0 |
| Natural SAM3 wrist miss, missing instance only | 9 | 0 / 0 / 9 | 0 / 0 / 9 | 0 / 0 / 9 |

Only one natural wrist miss had another wrist candidate available, so the injected misses provide the larger test of incorrect substitutions. Molmo2-ER returned six invalid responses, including two repetitions of the sole wrist label in injected miss cases. Valid responses omitted at least one requested head label in 22 cases. Invalid responses contribute unmatched decisions for that case. The result covers this simulator setup, one mug shape, two fixed camera poses, and a single threshold setting. The injected misses preserve the original RGB scene. Per-candidate scores and model outputs are in `outputs/instance-pairing/results.json` and `outputs/instance-pairing/predictions/` after the run.

## Run

From the reproduction repository root, with the existing Python environment, local checkpoints, and an available CUDA GPU for the model stages:

```bash
out=outputs/instance-pairing
MUJOCO_GL=egl .venv/bin/python validation/instance-pairing/capture.py render "$out"
HF_HUB_OFFLINE=1 .venv/bin/python validation/instance-pairing/capture.py segment "$out"
HF_HUB_OFFLINE=1 PYTHONPATH=assets/multiview/molmo-deps .venv/bin/python validation/instance-pairing/evaluate.py predict "$out"
.venv/bin/python validation/instance-pairing/evaluate.py score "$out"
```

For Mesa software rendering, the verified render command also sets `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json` and `LIBGL_ALWAYS_SOFTWARE=1`. Use a new output directory when changing experiment inputs or model settings. The predictor resumes existing responses in the same output directory. The scorer verifies that all expected cases have predictions.
