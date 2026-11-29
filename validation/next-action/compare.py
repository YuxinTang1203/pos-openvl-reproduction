"""Paired closed-set next-action replay, each policy call gets a fresh context."""
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

from coarse import ROOT, SCENES
from protocol import trials
from pyrualean.task_relations import ask_image_json, observe_task_relations


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def evaluate(row):
    scene, stage, target, instruction, candidates = row
    dest = ROOT / "predictions" / f"{scene}-{stage}.json"
    if dest.exists():
        return read(dest)
    image = (SCENES[scene] / "home_cam_head.png").read_bytes()
    model = os.environ["PYRUALEAN_MODEL"]

    def ask(prompt):
        return ask_image_json(image, prompt)

    coarse = read(ROOT / "coarse" / (scene+".json"))
    ordered = list(candidates)
    rng = random.Random(f"pyrua-relations-v1/{scene}/{stage}")
    rng.shuffle(ordered)
    choices = {chr(65+i): {"command":action, "xy":[round(x*1000/640),round(y*1000/480)]}
               for i,(action,(x,y)) in enumerate(ordered)}
    prompt = (f"{instruction}\nShared native locate results (centroid_rc in raw 480x640 pixels): "
              f"{json.dumps(coarse)}\nCandidate commands, aim points in head-image xy 0..1000: "
              f"{json.dumps(choices)}. Use visual evidence to choose the best next command. "
              'Return {"choice":"A"} with the selected letter.')
    task = scene.split("-")[0]
    checkpoint = ROOT / "observations" / dest.name
    if checkpoint.exists():
        relations = read(checkpoint)
    else:
        relations = observe_task_relations(task, target, ask)
        save(checkpoint, relations)
    output = {}
    arms = ["locate","relations"]
    rng.shuffle(arms)
    for arm in arms:
        p = prompt if arm == "locate" else prompt+"\nExtra RGB landmark measurements: "+json.dumps(relations)
        choice = ask(p).get("choice")
        if choice not in choices:
            raise ValueError(f"Invalid choice in {scene}/{stage}/{arm}: {choice}")
        output[arm] = choice
    truth = chr(65 + ordered.index(candidates[0]))
    record = dict(scene=scene,stage=stage,model=model,instruction=instruction,
                  choices=choices,reference=truth,relations=relations,answers=output,
                  correct={k:v==truth for k,v in output.items()})
    save(dest,record)
    print(scene,stage,record["correct"],flush=True)
    return record


if __name__ == "__main__":
    buttons = {int(k): v for k,v in read(ROOT/"button-labels.json").items()}
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(evaluate, trials(buttons)))
    summary = {}
    for group in ["hang","pour","button","all","reset","specified_stage"]:
        if group in ("reset", "specified_stage"):
            rows = [r for r in records if (r["stage"] == "reset") == (group == "reset")]
        else:
            rows = [r for r in records if group=="all" or r["scene"].startswith(group+"-")]
        summary[group] = {"n": len(rows), **{arm: sum(r["correct"][arm] for r in rows)
                  for arm in ("locate","relations")},
                  "gained": sum(r["correct"]["relations"] and not r["correct"]["locate"] for r in rows),
                  "lost": sum(r["correct"]["locate"] and not r["correct"]["relations"] for r in rows)}
    save(ROOT/"summary.json",summary)
    print(summary)
