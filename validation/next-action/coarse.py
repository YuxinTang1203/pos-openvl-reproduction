"""Run native RGB locate once per scene and share its complete result across arms."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pyrualean.hosts.robodojo_native import _Primitives
from pyrualean.hosts.robodojo_tools import locate
from pyrualean.hosts.sam3_local import LocalSam3

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "active-mug-views" / "heldout-runs"
SCENES = {**{f"hang-{i}": OLD / f"layout-{i}" for i in (2, 3, 4)},
          "pour-0": OLD / "layout-pour-0", "button-0": ROOT / "button-0"}
for i in (1, 2):
    SCENES[f"pour-{i}"] = ROOT / f"pour_liquid_into_cup-{i}"
    SCENES[f"button-{i}"] = ROOT / f"press_by_number-{i}"
QUERIES = {"hang": ["mug", "wooden mug rack"], "pour": ["bottle", "cup"],
           "button": ["red button", "blue button", "number card"]}

if __name__ == "__main__":
    sam = LocalSam3(checkpoint=str(ROOT.parents[1] / "assets/sam3.pt"), cuda_device=0)
    for scene, directory in SCENES.items():
        dest = ROOT / "coarse" / (scene + ".json")
        if dest.exists() or not (directory / "home.json").exists():
            continue
        home = json.loads((directory / "home.json").read_text())["home"]
        obs = {"state": home["robot_state"], "vision": {
            k: {**{m: np.asarray(v[m]) for m in ("intrinsic_matrix", "extrinsic_matrix")},
                "color": np.asarray(Image.open(directory / v["image"]).convert("RGB"))}
            for k, v in home["cameras"].items()}}
        primitives = _Primitives(SimpleNamespace(get_obs=lambda: obs), sam)
        result = {query: locate(primitives, query) for query in QUERIES[scene.split("-")[0]]}
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(json.dumps(result, indent=2, default=lambda x: x.tolist()))
        print(scene, "done", flush=True)
