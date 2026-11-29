"""Score the frozen supplemental grasp receipt on all audited grasp attempts."""

from collections import Counter
import json
import numpy as np
from archive import BASE, OUT, records, robot_joints
from pyrualean.multiview_lift import assess
from pyrualean.hosts import robodojo_kinematics as kin


def evaluate():
    output = []
    for path in sorted(OUT.glob("*-*/*/tracks.json")):
        folder = BASE / path.parent.parent.name / path.parent.name
        truth = json.loads((folder / "feedback-score.json").read_text())
        receipts = records(folder / "observation_phases/events.jsonl")
        referenced = {
            (r["arm"], r["source_step"])
            for r in receipts
            if r["type"] == "precision_execution" and r.get("reference")
        }
        actions = [a for a in records(folder / "calls.jsonl") if a["stateful"]]
        ends = np.cumsum([0] + [a["env_steps"] or 0 for a in actions])
        joints = robot_joints(folder)
        tracks = json.loads(path.read_text())
        for act in truth["details"]:
            if act["operation"] != "grasp":
                continue
            arm = act["arm"]
            end = act["after"]
            old = act["feedback"]
            match = next(
                (
                    r
                    for r in tracks
                    if r["after_step"] == end
                    and r["kind"] == "grasp"
                    and r["arm"] == arm
                ),
                None,
            )
            status = old
            vote = None
            if (
                old == "unknown"
                and match
                and (arm, match["source_step"]) in referenced
                and end > 0
                and ends[end] in joints
            ):
                tcp = [
                    kin.tcp(kin.fk(arm, joints[t][arm]))
                    for t in (ends[end - 1], ends[end])
                ]
                vote = assess(match, tcp[1] - tcp[0])
                status = vote["status"]

            def label(result):
                return ("T" if ((result == "confirmed") == act["truth"]) else "F") + (
                    "P" if result == "confirmed" else "N"
                )

            output.append(
                dict(
                    run=str(folder.relative_to(BASE)),
                    after=end,
                    arm=arm,
                    truth=act["truth"],
                    previous=old,
                    old=label(old),
                    new=label(status),
                    vote=vote,
                )
            )
    return output


if __name__ == "__main__":
    rows = evaluate()
    (OUT / "lift-feedback-score.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(len(rows), *[dict(Counter(r[k] for r in rows)) for k in ("old", "new")])
