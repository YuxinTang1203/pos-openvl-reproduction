"""Replay object selection and part pointing on the newly acquired RGB pairs."""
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
report = json.loads((folder / "capture.json").read_text())
prior = json.loads((here.parents[1] / "outputs/formal-part-grounding/hang_mugs/layout0-perception-replay.json").read_text())
model = load_model(here.parents[1] / "assets/multiview/molmo2-er", low_vram=True)
zoom = Zoom_In_Tool()
rows = []
for index, row in enumerate(report["targets"]):
    shot = row.get("active_capture", report["home"])
    metas = [shot["cameras"][c] for c in ("cam_head", "cam_right_wrist")]
    images = [Image.open(folder / m["image"]).convert("RGB") for m in metas]
    if row["steps"]:
        centers = predict(*model, images, row["query"])["rc"]
        crops = [(i, *crop_image(images[i], xy, zoom)) for i, xy in enumerate(centers) if xy is not None]
        parts = [None, None]
        if crops:
            local = predict(*model, [item[1] for item in crops], "the handle of the mug nearest the center of the image")["rc"]
            for (i, _, box), rc in zip(crops, local, strict=True):
                if rc is not None:
                    parts[i] = [rc[0]+box[1], rc[1]+box[0]]
    else:
        centers = prior["predictions"][index]["centers_rc"]
        parts = prior["predictions"][index]["handles_rc"]
    active = measure(metas, [np.asarray(im) for im in images], centers, parts)
    result = dict(query=row["query"], fixed=row["fixed"], active=active, steps=row["steps"],
                  centers_rc=centers, handles_rc=parts)
    for im, center, part, camera in zip(images, centers, parts, ("head","wrist"), strict=True):
        d = ImageDraw.Draw(im)
        if center is not None:
            y,x = center
            d.ellipse((x-7,y-7,x+7,y+7), outline="cyan",width=2)
        if part is not None:
            y,x = part
            d.line((x-6,y,x+6,y),fill="magenta",width=2)
            d.line((x,y-6,x,y+6),fill="magenta",width=2)
        im.save(folder / f"marked_{index}_{camera}.png")
    rows.append(result)
    (folder / "results.json").write_text(json.dumps(rows, indent=2))
    print(result, flush=True)
