"""Complete paired RGB-policy episodes. The recorder runs only in the evaluator."""
from pathlib import Path
import sys
from record_feedback_truth import prepare

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO/"outputs/ordered-transport-ab"
sys.path.insert(0,str(REPO/"validation/pretrained-transfer"))
from run_contact_pair import run, complete

if __name__ == "__main__":
    for spec in sys.argv[1:]:
        task, seed, mode = spec.split(":")
        dest = ROOT/f"{task}-{seed}"/mode
        if complete(dest):
            continue
        if dest.exists():
            raise RuntimeError(f"inspect incomplete episode {dest}")
        print(spec, flush=True)
        run(task,int(seed),mode,root=ROOT,prepare=prepare)
        if not complete(dest):
            raise RuntimeError(f"incomplete episode {dest}")
