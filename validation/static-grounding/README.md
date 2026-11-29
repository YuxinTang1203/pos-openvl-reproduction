# Fixed-camera relational and part grounding

Each of six static MuJoCo scenes contains two identical instances and a blue reference box. The object categories are mug, pitcher, and drawer. Between the two layouts only the reference moves. The two calibrated inputs are the RoboDojo head and right wrist cameras at predetermined joint states. The robot takes zero additional steps. Two additional instance-only queries probe selection independently of part pointing. Four English part queries per scene cross the closer/farther relation with two visible surface parts. The rim label covers the physical lip. This experiment does not estimate the centre of the empty opening.

The native PyRUA `locate` baseline receives the instance phrase. The scorer assigns its mask an instance when more than half its pixels belong to that instance. The same instance request is shared between the two part queries and counted once in the instance-only summary. Mask-based selections use a majority-overlap criterion. Point-based selections must land on a visible instance pixel. Native locate has no separate part-point output. The template-only control parses this fixed grammar, segments objects and the reference with SAM3, estimates near/far from projected mask bases on the tabletop, then segments the requested part in the selected crop. This control uses the known grammar and table plane.

Both Molmo2-ER arms receive the same natural-language prompt and two images. One sees RGB. The other sees numbered overlays returned by the PyRUA OpenVL grounding tool for the object noun in each view. When grounding returns zero candidates, the overlay equals the original image. The experiment exercises the actual OpenVL component under fixed orchestration. It does not call the project's configured remote policy model. Predicted text and parsed points are saved by query. The released Molmo2-ER revision is `dab22564403d2607855bb1fffb0721285b445081`. Precision is recorded with each prediction.

`capture.py` uses a separate single-sample rendering context (to avoid blended ID colours at edges) for simulator instance, part and metric-depth labels. The predictors receive RGB and prompts. The structured control and triangulation also receive public calibration. Each semantic hit requires the pixel to land on the intended instance or on the requested visible part of that instance. An absent or ambiguous point counts as a miss and is also reported separately. A hit in two views requires both predictions to be correct for that query.

MASt3R supplies image correspondences. PyRUA triangulates with the known camera matrices and its default reprojection and parallax gates. An oracle source anchor is the most interior visible target-part pixel. The oracle metric is Euclidean error relative to simulator depth at that pixel. With predicted anchors, target-region error is the distance from the estimated 3D point to the nearest visible target-part surface pixel in 3D. The source-only diagnostic accepts a match within 3 pixels. The two-view result additionally requires the target match to lie within 12 pixels of the independently predicted wrist point. This pixel agreement can reject two valid points on different ends of a long handle. The 5 mm rate is a descriptive benchmark tolerance. Neither pixel agreement nor that tolerance certifies contact or task success.

From the repository root, with the project's Python environment, loopback SAM3 service and an admitted GPU available:

```bash
export MUJOCO_GL=egl
run=validation/static-grounding/run
.venv/bin/python validation/static-grounding/capture.py "$run" --sam-url http://127.0.0.1:47821
.venv/bin/python validation/static-grounding/structured.py "$run" --sam-url http://127.0.0.1:47821
.venv/bin/python validation/static-grounding/geometry.py "$run"
HF_HUB_OFFLINE=1 PYTHONPATH=assets/multiview/molmo-deps .venv/bin/python validation/static-grounding/point.py "$run"
.venv/bin/python validation/static-grounding/score.py "$run"
```

The geometry runner uses the project's existing GPU UUID environment and local MASt3R assets. The point runner uses the local Molmo2-ER weights and an isolated inference dependency directory (Transformers 4.57.1, huggingface-hub 0.36.0, tokenizers 0.22.1, accelerate 1.11.0, av 16.0.1, bitsandbytes 0.49.2).

## Object selection followed by local part pointing

Run `compare_crop.py` with the same interpreter, offline environment and run directory as `point.py`. It reuses the recorded full-image Molmo2-ER instance predictions and direct-pointing controls. For each selected instance pixel in each camera, the OpenVL Zoom_In_Tool extracts a window 32% of the original width and 40% of the height, clipped to the frame. The same Molmo2-ER then receives the two RGB crops and a part query referring to the object nearest each crop's centre. Missing selections or missing part predictions remain misses. Each crop point is translated back into its original camera frame before scoring with the existing MASt3R matches. The assessor labels are used only after inference. The paired trial and category results are in `run/crop-comparison.json` and each scene's `crop-points.json` retains the model output and crop bounds.

## Geometry backends on frozen part predictions

Run `MUJOCO_GL=egl .venv/bin/python validation/static-grounding/compare_depth.py validation/static-grounding/run` with the original capture renderer and the local SAM3 service. The replay checks both RGB images against the archive, and only those two cameras are visible to the geometry methods. All methods use the saved object-then-crop predictions and take zero new observations.

* Native locate uses a SAM3 mask prompted by the selected head-camera instance pixel, then native `locate_mask` and `back_project` at the predicted part pixel. Only an object-surface result counts. A point on the table fallback counts as missing. The native geometry can use its own single-view shape prior.
* Classical calibrated stereo searches the epipolar line within 12 wrist-image pixels of the predicted part. It compares warped 11-by-11 grayscale patches using normalized cross-correlation, a 0.70 score cutoff, a 0.03 margin over alternatives at least 3 pixels away, and the native triangulation validity checks. These are fixed pilot settings. A separate ray-only diagnostic directly triangulates the two predicted pixels.
* MASt3R uses the previous calibrated matches on the identical images and the previous 3-pixel head / 12-pixel wrist support gates.

The primary error is the distance to the nearest visible surface point of the requested part of the requested instance. The anchor error measures distance to simulator depth at the predicted source pixel. Rejections count against coverage and the overall 5 mm hit rate. The JSON includes all intersections of the three methods' returned trials for paired comparisons.
