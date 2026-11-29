"""Score frozen sensor-only predictions against the annotated instance and moving cap."""

import json
from functools import lru_cache
import numpy as np
from archive import BASE, OUT, records
from pyrualean.contact_face import fused_landing_xy
from pyrualean.hosts.robodojo_kinematics import TABLE_Z

DEST = OUT.parent / "contact-localization-ab"


def intended(task, layout, query):
    # These annotations are private to scoring. No closest-estimate matching.
    if task == "general_pickup":
        return "target"
    if task == "press_by_number":
        if "blue" in query:
            return "button2"
        if "middle" in query or "right red" in query:
            return "button1"
        if "left red" in query:
            return "button0"
    if task == "stack_blocks":
        categories = {"white": 18, "stripe": 6, "plain light": 15}
        choice = [
            category
            for description, category in categories.items()
            if description in query
        ]
        if len(choice) != 1:
            return None
        config = (
            BASE.parents[2]
            / f"RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0/{task}_{layout}.json"
        )
        blocks = json.loads(config.read_text())["Rigid"]["block"]
        labels = [b["label"] for b in blocks if b["category_idx"] == choice[0]]
        return labels[0] if len(labels) == 1 else None
    return None


def cap_local(cap_id, ratio):
    # Static mesh, joint and scale calibration come only from the scorer.
    return cap_rest(cap_id) + np.array([0, 0, (ratio - 1) * 0.01004])


@lru_cache
def cap_rest(cap_id):
    from pxr import Usd, UsdGeom, UsdPhysics

    path = (
        BASE.parents[2]
        / f"RoboDojo/Assets/Object/RoboDojo/Articulation/SpringButton/{cap_id:05}/object.usdz"
    )
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    joint = next(p for p in stage.Traverse() if p.IsA(UsdPhysics.PrismaticJoint))
    prim = stage.GetPrimAtPath(
        UsdPhysics.PrismaticJoint(joint).GetBody1Rel().GetTargets()[0]
    )
    verts = []
    for p in Usd.PrimRange(prim):
        if (
            p.IsA(UsdGeom.Mesh)
            and UsdGeom.Imageable(p).ComputeVisibility() != "invisible"
        ):
            transform = cache.GetLocalToWorldTransform(p)
            verts.extend(
                transform.Transform(tuple(map(float, v)))
                for v in UsdGeom.Mesh(p).GetPointsAttr().Get()
            )
    xyz = np.array(verts)
    return np.r_[(xyz.min(0)[:2] + xyz.max(0)[:2]) / 2, xyz[:, 2].max()]


def main():
    models = json.loads((DEST / "m2t2-five.json").read_text())
    archive = json.loads((DEST / "locate-geometry.json").read_text())
    faces = {
        r["key"]: r["face_xy"]
        for r in json.loads((DEST / "face-source.json").read_text())
    }
    details = []
    for row in archive:
        task, layout = row["scene"].rsplit("-", 1)
        folder = BASE / row["scene"] / "new"
        frame = next(
            r
            for r in records(folder / "bench/native-feedback-truth.jsonl")
            if r["step"] == row["native"]
        )
        label = intended(task, layout, row["query"])
        if not label or row["prior"] is None or row["prior_top"] is None:
            continue
        geom = json.loads((OUT / f"score-{task}.json").read_text())[layout][label]
        root = np.array(frame["positions"][label])
        delta = root - geom["root"]
        surface = row["surface"]
        grasp = task != "press_by_number"
        if grasp:
            if abs(delta[2]) > 0.005:  # Orientation not archived for carried objects.
                continue
            exact = np.asarray(geom["center"]) + delta
            base = row["prior"]
            other = None if not surface else [*surface[:2], (TABLE_Z + surface[2]) / 2]
        else:
            exact = root + cap_local(
                3 if label == "button2" else 2, frame["ratios"][label]
            )
            base = [*row["prior"][:2], row["prior_top"]]
            other = surface
        predictions = {
            "current": base,
            "multiview": other,
            "m2t2": (models.get(row["key"]) or {}).get("xyz"),
        }
        if not grasp:
            fused = fused_landing_xy(base, surface, faces.get(row["key"]))
            predictions["fused"] = [*fused, base[2]] if fused is not None else base
        errors = {}
        for name, point in predictions.items():
            if point is not None:
                diff = (np.asarray(point) - exact) * 1000
                errors[name] = dict(
                    height=float(abs(diff[2])), xy=float(np.linalg.norm(diff[:2]))
                )
        details.append(
            dict(
                key=row["key"],
                scene=row["scene"],
                native=row["native"],
                query=row["query"],
                operation="grasp" if grasp else "press",
                truth=exact.tolist(),
                errors=errors,
            )
        )
    (DEST / "scored-locations.json").write_text(json.dumps(details, indent=2))
    for op in ("grasp", "press"):
        for method in ("current", "multiview", "m2t2", "fused"):
            group = [
                r["errors"][method]
                for r in details
                if r["operation"] == op and method in r["errors"]
            ]
            if group:
                print(
                    op,
                    method,
                    len(group),
                    *[
                        round(float(np.median([r[k] for r in group])), 2)
                        for k in ("height", "xy")
                    ],
                )
    # Score actual issued movements and diagnostic variants at the same reference observation.
    actions = []
    for folder in sorted(BASE.glob("*/new")):
        if not (folder / "feedback-score.json").exists():
            continue
        ledger = [c for c in records(folder / "calls.jsonl") if c["stateful"]]
        native = np.r_[0, np.cumsum([c["env_steps"] or 0 for c in ledger])]
        packets = [r for r in archive if r["scene"] == folder.parent.name]
        scores = {r["key"]: r for r in details}
        events = [
            e
            for e in records(folder / "observation_phases/events.jsonl")
            if e["type"] == "precision_execution"
        ]
        for attempt in json.loads((folder / "feedback-score.json").read_text())[
            "details"
        ]:
            if not attempt.get("first") or "lo" not in attempt:
                continue
            op = attempt["operation"]
            first = attempt["first"]
            arm = attempt["arm"]
            e = next(
                (
                    e
                    for e in reversed(events)
                    if e.get("after_step") == (first - 1 if op == "grasp" else first)
                    and e["arm"] == arm
                ),
                {},
            )
            ref = e.get("reference") or {}
            matches = [
                r
                for r in packets
                if r["query"] == ref.get("target")
                and r["native"] == native[ref["step"]]
                and r["prior"] is not None
                and np.linalg.norm(np.subtract(r["prior"], ref["xyz_m"])) < 0.001
            ]
            scored = scores.get(matches[0]["key"]) if matches else None
            commanded = None
            simulated = None
            eligible = False
            if scored and op == "press":
                # Evaluate horizontal command independently of press stroke and dynamics.
                truth_xy = np.array(scored["truth"][:2])
                before = np.array(e["commanded_xyz_m"][:2])
                after = before
                packet = matches[0]
                alt = fused_landing_xy(
                    packet["prior"], packet["surface"], faces.get(packet["key"])
                )
                eligible = (
                    e["operation"] == "press"
                    and e["source_step"] - ref["step"] <= 12
                    and alt is not None
                    and np.linalg.norm(before - alt[:2]) <= 0.018
                )
                if eligible:
                    after = alt[:2]
                commanded = float(1000 * np.linalg.norm(before - truth_xy))
                simulated = float(1000 * np.linalg.norm(after - truth_xy))
            actions.append(
                dict(
                    scene=folder.parent.name,
                    first=first,
                    operation=op,
                    success=attempt["truth"],
                    frame=scored["key"] if scored else None,
                    errors=scored["errors"] if scored else None,
                    xy_current_mm=commanded,
                    xy_if_eligible_mm=simulated,
                    within_shift_and_age=bool(eligible),
                )
            )
    (DEST / "scored-actions.json").write_text(json.dumps(actions, indent=2))
    for op in ("grasp", "press"):
        for outcome in (True, False):
            group = [
                a for a in actions if a["operation"] == op and a["success"] == outcome
            ]
            print(
                op,
                outcome,
                "associated",
                sum(bool(a["errors"]) for a in group),
                "/",
                len(group),
            )


if __name__ == "__main__":
    main()
