"""Score only after inference, including successful and missed physical grasps."""

import json
import numpy as np
from archive import OUT, views
from pyrualean.contact_face import face_on_surface, fused_landing_xy
from scene_score import landmark_geometry
from score_live import target
from score_contact_localization import cap_local, DEST
from pyrualean.hosts.robodojo_kinematics import TABLE_Z


def main():
    predictions = json.loads((DEST / "m2t2-skills.json").read_text())
    surfaces = json.loads((DEST / "skill-geometry.json").read_text())
    outcomes = {
        (r["task"], r["layout"]): r
        for r in json.loads((OUT / "live-score.json").read_text())
        if r["variant"] == "baseline"
    }
    rows = []
    for scene, surface in surfaces.items():
        task, layout = scene.rsplit("-", 1)
        result = json.loads((OUT / "live" / scene / "baseline/result.json").read_text())
        frame = result["scoring_trajectory"][0]
        label = target(task, int(layout))
        geometry = landmark_geometry(task, int(layout), frame["positions"])[label]
        grasp = task != "press_by_number"
        current = result["perception"]["original"]
        if grasp:
            exact = np.array(geometry["center"])
            estimates = {
                "current": current["center_xyz"],
                "multiview": [*surface[:2], (TABLE_Z + surface[2]) / 2],
                "m2t2": (predictions.get(scene) or {}).get("xyz"),
            }
        else:
            exact = np.array(frame["positions"][label]) + cap_local(
                2, frame["ratios"][label]
            )
            estimates = {
                "current": [*current["center_xyz"][:2], current["top_z"]],
                "multiview": surface,
            }
            seed = np.asarray(estimates["current"])
            with np.load(OUT / "live" / scene / "baseline/input.npz") as packet:
                src = int(packet.get("source_camera", 0))
                cams = views({k: packet[k] for k in ("left", "right")})
                face = face_on_surface(
                    packet["rgb"][src], cams[src], packet["mask"], seed
                )
            fused = fused_landing_xy(seed, surface, face)
            estimates["fused"] = [*fused, seed[2]] if fused is not None else seed
        outcome = outcomes[(task, int(layout))]
        result = dict(
            scene=scene,
            operation="grasp" if grasp else "press",
            success=outcome["success"],
            physical_lift_mm=outcome["target_lift_mm"],
            cycles=outcome["counts"],
            estimates={},
        )
        for method, point in estimates.items():
            if point is not None:
                delta = (np.array(point) - exact) * 1000
                result["estimates"][method] = dict(
                    height_mm=abs(float(delta[2])),
                    xy_mm=float(np.linalg.norm(delta[:2])),
                )
        rows.append(result)
        print(
            scene,
            result["success"],
            [
                (k, round(v["height_mm" if grasp else "xy_mm"], 2))
                for k, v in result["estimates"].items()
            ],
        )
    (DEST / "scored-skill-contacts.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
