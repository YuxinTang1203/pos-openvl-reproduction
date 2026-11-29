"""Paired complete episodes from new layouts, with independent evaluator telemetry."""
import json
import sys
from pathlib import Path

from record_feedback_truth import prepare

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "outputs/ordered-contact-ab"
sys.path.insert(0, str(REPO / "validation/pretrained-transfer"))
from run_contact_pair import complete, run

if __name__ == "__main__":
    for spec in sys.argv[1:]:
        layout, mode = spec.split(":")
        folder = ROOT / f"press_by_number-{layout}" / mode
        if complete(folder):
            continue
        if folder.exists():
            raise RuntimeError(f"Inspect incomplete episode {folder}")
        print(layout, mode, flush=True)
        run("press_by_number",int(layout),mode,root=ROOT,prepare=prepare)
        if not complete(folder):
            raise RuntimeError(f"Incomplete episode {folder}")
