"""Compare independent handle points with a head-seeded upper handle attachment."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from openvlharness.services.tools.zoom_in_image_by_bbox.tool import Zoom_In_Tool
from pyrualean.molmo_point import load_model, predict
from pyrualean.part_grounding import crop_image
from views import measure

here = Path(__file__).resolve().parent
folder = here / "run-active"
capture = json.loads((folder / "capture.json").read_text())
baseline = json.loads((folder / "results.json").read_text())
model = load_model(here.parents[1] / "assets/multiview/molmo2-er", low_vram=True)
zoom = Zoom_In_Tool()
rows = []
canvas = Image.new("RGB", (720, 3*200), "white")

for i, (old, trial) in enumerate(zip(baseline, capture["targets"], strict=True)):
    shot = trial.get("active_capture", capture["home"])
    metas = [shot["cameras"][c] for c in ("cam_head", "cam_right_wrist")]
    images = [Image.open(folder / m["image"]).convert("RGB") for m in metas]
    head, wrist = [crop_image(im, center, zoom) for im, center in zip(images, old["centers_rc"], strict=True)]
    # Both inputs here are from the head camera; the wrist has no say in seed selection.
    seed = predict(*model, [images[0], head[0]],
                   f"the upper attachment where the handle meets the body of {old['query']}, nearest its rim (omit any image where it is hidden)")
    source = seed["rc"][1]
    marked = head[0].copy()
    target = None
    match = None
    if source is not None:
        y, x = source
        ImageDraw.Draw(marked).ellipse((x-7,y-7,x+7,y+7), outline="cyan", width=2)
        match = predict(*model, [marked, wrist[0]],
                        "the same physical spot on the mug as the center of the cyan circle in the first image. In the second image use its corresponding upper handle-to-body joint; omit that image if the joint is hidden")
        target = match["rc"][1]
    pts = [None if p is None else [p[0]+box[1], p[1]+box[0]]
           for p, (_,box) in zip([source,target], [head,wrist], strict=True)]
    result = measure(metas, [np.asarray(im) for im in images], old["centers_rc"], pts)
    marked_wrist = wrist[0].copy()
    if target is not None:
        y,x = target
        ImageDraw.Draw(marked_wrist).ellipse((x-7,y-7,x+7,y+7), outline="magenta", width=2)
    for k, im in enumerate((marked, marked_wrist)):
        im.thumbnail((350,175))
        canvas.paste(im,(k*360+5,i*200+20))
    ImageDraw.Draw(canvas).text((5,i*200), old["query"], fill="black")
    rows.append(dict(query=old["query"], original=old["active"], feature=result,
                     points_rc=pts, head_output=seed["raw"], wrist_output=match["raw"] if match else None))
    print(rows[-1],flush=True)
(folder/"feature-replay.json").write_text(json.dumps(rows, indent=2))
canvas.save(folder/"feature-replay.png")
