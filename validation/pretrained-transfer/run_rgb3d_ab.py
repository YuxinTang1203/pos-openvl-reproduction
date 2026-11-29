"""Run frozen RGB-only execution ablations on clean evaluator layouts."""
from pathlib import Path
import json
import sys
import time

from run_contact_pair import run, complete, cleanup_abandoned

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "outputs/rgb3d-closed-loop-ab"
sys.path.insert(0, str(PROJECT/"validation/failure-replay"))
from record_feedback_truth import prepare

CASES = (("general_pickup",50), ("stack_blocks",53), ("press_by_number",50), ("insert_tubes",53))

def officially_finished(folder):
    if complete(folder):
        return True
    result = folder/"result.json"
    if not result.exists() or json.loads(result.read_text())["status"]!="call_budget":
        return False
    official = list((folder/"bench/eval_result").rglob("_result.json"))
    return len(official)==1 and bool(json.loads(official[0].read_text()).get("details"))


if __name__ == "__main__":
    from score_rgb3d_ab import summary
    for task,seed in CASES:
        for mode in sys.argv[1:]:
            folder = ROOT/f"{task}-{seed}"/mode
            for attempt in range(2):
                if officially_finished(folder):
                    break
                if folder.exists():
                    cleanup_abandoned(folder)
                    failures = ROOT/"infrastructure"
                    failures.mkdir(exist_ok=True)
                    folder.rename(failures/f"{task}-{seed}-{mode}-{time.time_ns()}")
                print(task,seed,mode,flush=True)
                run(task,seed,mode,root=ROOT,prepare=prepare)
            if not officially_finished(folder):
                print("incomplete",folder,flush=True)
            summary()
