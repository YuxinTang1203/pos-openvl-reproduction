"""Replay archived policy calls, then evaluate frozen, independent interventions online."""
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "outputs/press-verification-ab"
ARCHIVE = REPO / "outputs/contact-localization-ab/press_by_number-46/on"


def replay(prompt, images, kit, **kwargs):
    messages = json.loads((ARCHIVE / "messages.json").read_text())
    for msg in messages:
        for call in msg.get("tool_calls", ()):
            if kwargs["should_stop"] and kwargs["should_stop"]():
                break
            fn = call["function"]
            kit.execute_tool(fn["name"], json.loads(fn["arguments"]))
    return dict(status="completed", returncode=0, policy="archived tool calls")


if __name__ == "__main__" and "--robot" in sys.argv:
    from pyrualean import play
    play.run_openai_agent = replay
    sys.exit(play.main())

if __name__ == "__main__":
    from record_feedback_truth import prepare
    sys.path.insert(0, str(REPO / "validation/pretrained-transfer"))
    from run_contact_pair import run, complete
    base = json.loads((ARCHIVE.parents[1] / "config-on.json").read_text())
    for layout, modes in [(46, ("baseline", "cycle", "height")),
                          (57, ("cycle", "height", "baseline")), (61, ("height", "baseline", "cycle"))]:
        for mode in modes:
            folder = ROOT / f"press_by_number-{layout}" / mode
            if complete(folder):
                continue
            if folder.exists():
                raise RuntimeError(f"Inspect incomplete trial {folder}")
            config = dict(base, press_cycle_gate=mode=="cycle", pixel_height_recheck=mode=="height")
            (ROOT / f"config-{mode}.json").write_text(json.dumps(config, indent=2))
            print(layout, mode, flush=True)
            run("press_by_number", layout, mode, root=ROOT, prepare=prepare,
                entry=[str(Path(__file__).resolve())] if layout==46 else None)
            if not complete(folder):
                raise RuntimeError(f"Incomplete trial {folder}")
