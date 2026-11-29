"""Replay the actual stored replies through the deployed parser without an API call."""
import json
from infer import ROOT, queries, observe_task_relations, save

report = {}
for scene, name, target in queries():
    obs = json.loads((ROOT/"outputs"/f"{scene}-{name}.json").read_text())
    out = observe_task_relations(scene.split("-")[0], target, lambda _: obs["raw"])
    for key, xy in obs["normalized"]["points"].items():
        assert out["points"][key] == xy
    if scene.startswith("pour"):
        for key in ("mouth","rim"):
            assert out["points"][key] == obs["raw"][key]
    report[f"{scene}-{name}"] = out
save(ROOT/"parser-replay.json",report)
print({key:v["points"] for key,v in report.items() if key.startswith("pour")})
