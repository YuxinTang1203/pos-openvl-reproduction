"""Score locked feedback trials from evaluator-only native state and archived online decisions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from pyrualean.hosts import robodojo_kinematics as kin


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def array(row, name):
    return np.array(row["positions"][name])


def arm_point(row, arm):
    return kin.tcp(kin.fk(arm, row["joints"][arm]))


def score(folder):
    result = json.loads((folder / "result.json").read_text())
    raw = read(folder / "bench/native-feedback-truth.jsonl")
    frames = {r["step"]: r for r in raw}
    assert list(frames) == list(range(max(frames) + 1)), "native state gap"
    calls = [r for r in read(folder / "calls.jsonl") if r["stateful"]]
    events = [r for r in read(folder / "observation_phases/events.jsonl") if r["type"] == "contact_outcome"]
    presses = result["task"] == "press_by_number"
    attempts = []
    closed = {}
    down = {}
    native = 0
    call_ends = [0]
    acting_arms = {}
    discrepancies = []
    def finish_lift(arm, step, native):
        b = frames[native]
        end = arm_point(b, arm)
        if not presses and closed.get(arm):
            name, lo, first = closed[arm]
            dz = (array(b,name)-array(frames[lo],name))[2]
            tcp_delta = end-arm_point(frames[lo],arm)
            relative_drift = np.linalg.norm(array(b,name)-array(frames[lo],name)-tcp_delta)
            # A lift must give enough travel to test following. Match carried-object
            # displacement and preserve the offset from the closing gripper.
            success = (tcp_delta[2] >= .012 and dz >= .65*tcp_delta[2]
                       and relative_drift <= .025 and np.linalg.norm(array(frames[lo],name)-arm_point(frames[lo],arm)) <= .085)
            attempts.append(dict(operation="grasp", arm=arm, first=first, after=step, lo=lo, hi=native,
                                 label=name, truth=bool(success), target_dz_m=float(dz),
                                 tcp_dz_m=float(tcp_delta[2]), relative_drift_m=float(relative_drift)))
            closed[arm] = None

    for step, row in enumerate(calls, 1):
        p = row["kwargs"]
        arm = p.get("arm", "right")
        op = row["tool"]
        n = row["env_steps"] or 0
        before = native
        ledger_end = before + n
        # trial_end replaces the final observation. Tools can acknowledge the
        # previous native step while the evaluator has applied one more action.
        if step == len(calls) and ledger_end + 1 == max(frames) and (row["summary"] or {}).get("steps_used") == n+1:
            n += 1
        native += n
        call_ends.append(native)
        acting_arms.update((idx, arm) for idx in range(before+1, native+1))
        if native > max(frames):
            # At environment termination the bridge can acknowledge a command
            # with the last observation, without advancing the physics counter.
            raise ValueError(f"action ledger extends beyond truth at {step}: {native}/{max(frames)}")
        if op == "home" and n:
            for side in (("left", "right") if arm == "both" else (arm,)):
                if presses and side in down:
                    lo, first = down.pop(side)
                    attempts.append(dict(operation="press", arm=side, first=first, after=step, lo=lo, hi=native))
                if arm_point(frames[native], side)[2] > arm_point(frames[before], side)[2]+.008:
                    finish_lift(side, step, native)
            continue
        if arm == "both":
            continue
        a, b = frames[before], frames[native]
        start, end = arm_point(a, arm), arm_point(b, arm)
        reported = (row["summary"] or {}).get("final_xyz")
        if reported:
            discrepancies.append(float(min(np.linalg.norm(arm_point(frames[i],arm)-reported) for i in {native,ledger_end})))
        if not n:
            continue
        grip = p.get("gripper", 0)
        if not presses and grip < 0:
            closed.pop(arm, None)
        if not presses and grip > 0 and (op == "grip" or (arm not in closed and op=="move_pose")):
            if op == "grip" or np.linalg.norm(start[:2]-np.array(p["xyz"][:2])) < .06:
                if op=="grip" or arm not in closed:
                    name = min(a["positions"], key=lambda k: np.linalg.norm(array(a,k)-start))
                    if op=="grip" or np.linalg.norm(array(a,name)-start) <= .085:
                        # A carried target is already scored until release or a fresh explicit close.
                        closed[arm] = (name, before, step)
        if op != "move_pose":
            continue
        goal = np.array(p["xyz"])
        if presses and goal[2] < start[2]-.003 and goal[2] <= kin.TABLE_Z+.105:
            down.setdefault(arm, (before, step))
        if goal[2] <= start[2]+.008:
            continue
        if presses and arm in down:
            lo, first = down.pop(arm)
            attempts.append(dict(operation="press", arm=arm, first=first, after=step, lo=lo, hi=native))
        finish_lift(arm, step, native)
    assert native == max(frames), (native, max(frames))
    if discrepancies and max(discrepancies) > .003:
        raise ValueError(f"online TCP alignment error: {max(discrepancies)}")
    for arm, (lo, step) in down.items():
        attempts.append(dict(operation="press", arm=arm, first=step, after=len(calls), lo=lo, hi=native))
    cycles = []
    if presses:
        for name, ratio in frames[0]["ratios"].items():
            down_at = None
            released = ratio > .9
            for i in range(1, native+1):
                r = frames[i]["ratios"][name]
                if released and r < .5:
                    down_at = i
                    released = False
                if r > .9:
                    if down_at is not None:
                        cycles.append(dict(label=name, arm=acting_arms[down_at], down=down_at, up=i))
                        down_at = None
                    released = True
    used = set()
    details = []
    for att in attempts:
        matches = [i for i,e in enumerate(events) if i not in used and e["after_step"]==att["after"]
                   and e["arm"]==att["arm"] and e["operation"]==att["operation"]]
        event = events[matches[0]] if matches else {}
        used.update(matches[:1])
        positive = event.get("status")=="confirmed"
        if att["operation"]=="grasp":
            truth = att["truth"]
        else:
            # Two arms can interleave contacts on the same button. A receipt
            # can only confirm a cycle since its own recorded approach began.
            source_native = call_ends[event["source_step"]] if event else att["lo"]
            candidates = [c for c in cycles if not c.get("matched") and c["arm"] in (att["arm"],"both")
                          and max(source_native,att["lo"]) < c["down"] <= att["hi"]
                          and c["up"] <= att["hi"]]
            center = event.get("center_xy_m")
            if center is not None:
                label = min(frames[att["lo"]]["positions"],
                            key=lambda k: np.linalg.norm(array(frames[att["lo"]],k)[:2]-center))
                candidates = [c for c in candidates if c["label"]==label]
            truth = bool(candidates)
            if truth:
                c = candidates[0]
                c["matched"] = True
                att.update(label=c["label"], down=c["down"], up=c["up"])
        details.append({**att,"truth":truth,"feedback":event.get("status","absent"),
                        "score":("TP" if positive else "FN") if truth else ("FP" if positive else "TN")})
    for c in cycles:
        if not c.get("matched"):
            details.append(dict(operation="press", truth=True, feedback="absent", score="FN", **c))
    for i, e in enumerate(events):
        if i not in used:
            details.append(dict(operation=e["operation"], arm=e["arm"], after=e["after_step"],
                                truth=False, feedback=e["status"], reason="unmatched receipt",
                                score="FP" if e["status"]=="confirmed" else "TN"))
    counts = {op: dict(Counter(d["score"] for d in details if d["operation"]==op))
              for op in ("grasp","press")}
    return dict(task=result["task"], seed=result["seed"], success=result["environment_success"],
                status=result["status"], reason=result["reason"], native_steps=native,
                counts=counts, max_tcp_alignment_error_m=max(discrepancies,default=0),
                untested_closures=[arm for arm,item in closed.items() if item], details=details)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs="+")
    args = cli.parse_args()
    for folder in args.folders:
        report = score(folder)
        (folder / "feedback-score.json").write_text(json.dumps(report, indent=2)+"\n")
        print(folder, report["success"], report["counts"])
