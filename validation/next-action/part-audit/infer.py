"""Independently query only the frozen perception module on the nine head RGBs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare import ask_image_json, observe_task_relations, save
from coarse import SCENES

ROOT = Path(__file__).resolve().parent

def queries():
    for scene in SCENES:
        task = scene.split("-")[0]
        if task == "hang":
            for n, word in enumerate(("leftmost", "middle", "rightmost")):
                yield scene, f"mug{n}", f"the {word} mug ordered by body center"
        else:
            target = {"pour": "the bottle and its receiving cup", "button": "the button caps and their number cards"}
            yield scene, task, target[task]

def run(item):
    scene, name, target = item
    dest = ROOT / "outputs" / f"{scene}-{name}.json"
    if dest.exists():
        return
    image = (SCENES[scene] / "home_cam_head.png").read_bytes()
    raw = []
    def ask(prompt):
        response = ask_image_json(image, prompt)
        raw.append(response)
        return response
    normalized = observe_task_relations(scene.split("-")[0], target, ask)
    save(dest, dict(scene=scene, target=target, normalized=normalized, raw=raw[0]))
    print(scene, name, flush=True)

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run, queries()))
