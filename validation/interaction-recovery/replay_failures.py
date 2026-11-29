"""Apply the task-independent admission rule to real recorded cells."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from pyrualean.failure_dependencies import FailureDependencies
from pyrualean.interaction_recovery import after_failure


def replay(folder):
    ledger = {row["index"]: row for line in (folder / "calls.jsonl").read_text().splitlines()
              if (row := json.loads(line))}
    dependencies = FailureDependencies()
    failure_reasons = Counter()
    pauses = []
    for line in (folder / "general_harness/events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event.get("event") != "progress_feedback":
            continue
        pending = {}
        for action in event["feedback"]["action_outcomes"]:
            record = SimpleNamespace(**ledger[action["call"]])
            if record.tool not in ("move_pose", "grip"):
                continue
            arm, grip = record.kwargs.get("arm"), record.kwargs.get("gripper", 0)
            earlier = pending.get(arm)
            if earlier and after_failure(earlier, "move_to" if record.tool == "move_pose" else "set_gripper",
                                         grip, 1, -1):
                pauses.append(dict(cell=event["sequence"], source_call=earlier["source"]["call"],
                                   affected_call=record.index, reason=earlier["reason"]))
                break  # The real controller would pause the rest of this cell.
            observation = dependencies.observe(record, close=1, open_=-1, cell=event["sequence"])
            if observation and observation["review_required"]:
                failure_reasons[observation["reason"]] += 1
                pending[arm] = observation
            elif observation:
                pending.pop(arm, None)
    return dict(archive=str(folder), reasons=dict(failure_reasons), paused_cells=pauses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([replay(folder) for folder in args.archive], indent=2))
