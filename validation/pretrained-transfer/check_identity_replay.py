"""Apply the deployed identity check on the last RGB frame of each candidate grasp."""

import json
from types import SimpleNamespace
from collections import Counter
import numpy as np
from archive import BASE, OUT, records, videos, frames, CAMERAS, robot_joints
from pyrualean.multiview_lift import verify_identity
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts.sam3_service import RemoteSam3
from urllib.request import urlopen


def run():
    url = "http://127.0.0.1:47821"
    segmenter = RemoteSam3(url, timeout_s=60)
    data = json.loads((OUT / "lift-feedback-score.json").read_text())
    for d in data:
        vote = d["vote"]
        d["verified"] = d["old"]
        if (vote or {}).get("status") != "confirmed":
            continue
        folder = BASE / d["run"]
        events = records(folder / "observation_phases/events.jsonl")
        track = next(
            t
            for t in json.loads((OUT / d["run"] / "tracks.json").read_text())
            if t["after_step"] == d["after"]
            and t["arm"] == d["arm"]
            and t["kind"] == "grasp"
        )
        report = next(
            r
            for r in events
            if r["type"] == "precision_execution"
            and r["source_step"] == track["source_step"]
            and r["arm"] == d["arm"]
        )
        ref = report["reference"]
        named = any(
            r["type"] == "precision_target"
            and r.get("source") == "locate"
            and r.get("target") == ref["target"]
            and r.get("step") == ref["step"]
            for r in events
        )
        end = track["times"][-1]
        rgb = frames(videos(folder), [end])[:, 0]
        joints = robot_joints(folder)[end]
        state = {}
        for side, q in joints.items():
            t = kin.fk(side, q)
            state[side + "_ee_pose"] = [*t[:3, 3], *kin.quat_wxyz(t[:3, :3])]
        obs = dict(
            state=state, vision={cam: {"color": im} for cam, im in zip(CAMERAS, rgb)}
        )
        primitives = SimpleNamespace(
            env=SimpleNamespace(get_obs=lambda: obs), sam3_client=segmenter
        )
        with urlopen(url + "/health", timeout=10) as stream:
            assert json.load(stream)["ready"]
        result = verify_identity(
            vote,
            primitives,
            np.asarray(track["seed"]),
            ref["target"] if named else None,
        )
        d["identity_evidence"] = result
        if result["status"] == "confirmed":
            d["verified"] = d["new"]
    (OUT / "identity-score.json").write_text(json.dumps(data, indent=2) + "\n")
    for variant in ("old", "new"):
        g = [d for d in data if d["run"].endswith(variant)]
        print(variant, dict(Counter(d["verified"] for d in g)))


if __name__ == "__main__":
    run()
