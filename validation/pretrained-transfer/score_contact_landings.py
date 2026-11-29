"""Score accepted online XY estimates on named stationary switches only."""

import json
from pathlib import Path

import numpy as np

from score_contact_localization import DEST, cap_rest
from pyrualean.hosts.robodojo_kinematics import rot_from_quat


def target(items, text):
    words = set(text.lower().replace("_", " ").split())
    matching = items
    if words.intersection(("red", "orange")):
        matching = [i for i in items if i["category_idx"] == 2]
    elif "blue" in words:
        matching = [i for i in items if i["category_idx"] == 3]
    if "middle" in words or "center" in words or "central" in words:
        match = sorted(items, key=lambda i: i["default_pos"][0])[len(items) // 2]
        return match if match in matching else None
    if not matching:
        return None
    if "left" in words or "leftmost" in words:
        return min(matching, key=lambda i: i["default_pos"][0])
    if "right" in words or "rightmost" in words:
        return max(matching, key=lambda i: i["default_pos"][0])
    return matching[0] if len(matching) == 1 else None


def main():
    rows = []
    for p in sorted(DEST.glob("press_by_number-*/on/observation_phases/events.jsonl")):
        folder = p.parents[1]
        if not list((folder / "bench/eval_result").rglob("_result.json")):
            continue
        layout = folder.parent.name.rsplit("-", 1)[1]
        path = (
            DEST.parents[2]
            / f"RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0/press_by_number_{layout}.json"
        )
        items = json.loads(path.read_text())["Articulation"]["SpringButton"]
        for e in map(json.loads, p.open()):
            obs = e.get("surface_observation") or {}
            if not obs.get("applied"):
                continue
            ref = e["reference"]
            item = target(items, ref.get("identity_query") or ref["target"])
            row = dict(
                layout=int(layout),
                step=e["source_step"],
                query=ref["target"],
                label=None,
            )
            if item:
                cap = cap_rest(item["category_idx"]) * item["scale"]
                xy = (
                    np.asarray(item["default_pos"])
                    + rot_from_quat(item["default_ori"]) @ cap
                )[:2]
                row["label"] = item["label"]
                for name, point in (
                    ("reference", ref["xyz_m"]),
                    ("fused", obs["xyz"]),
                    ("final_tcp", e.get("final_xyz_m")),
                ):
                    row[name + "_xy_mm"] = (
                        None
                        if point is None
                        else float(1000 * np.linalg.norm(point[:2] - xy))
                    )
            rows.append(row)
    (DEST / "online-landings.json").write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
