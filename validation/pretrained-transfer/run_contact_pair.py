"""Run missing complete A/B episodes, retaining failed infrastructure attempts separately."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from score_contact_online import ROOT, main as score

REPO = ROOT.parents[1]


def complete(folder):
    paths = list((folder / "bench/eval_result").rglob("_result.json"))
    if len(paths) != 1 or not (folder / "result.json").exists():
        return False
    report = json.loads((folder / "result.json").read_text())
    return report["status"] in ("completed", "timeout") and bool(
        json.loads(paths[0].read_text()).get("details")
    )


def archive(folder):
    if folder.exists():
        failure = ROOT / "infrastructure"
        failure.mkdir(exist_ok=True)
        folder.rename(failure / f"{folder.parent.name}-{folder.name}-{time.time_ns()}")


def cleanup_abandoned(folder):
    # Only the render process of a finished, abandoned episode in this exact bench.
    logfile = folder / "robodojo_eval_client.log"
    if (
        not (folder / "result.json").is_file()
        or not logfile.exists()
        or "[PhysX] broken envs=" not in logfile.read_text(errors="replace")
    ):
        return
    target = (folder / "bench").resolve()
    for item in Path("/proc").glob("[0-9]*"):
        try:
            if (item / "cwd").readlink() != target or "python" not in (
                item / "comm"
            ).read_text():
                continue
            pid = int(item.name)
            os.kill(pid, signal.SIGTERM)
            time.sleep(3)
            if item.exists() and (item / "cwd").readlink() == target:
                os.kill(pid, signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


def run(task, layout, mode, *, root=ROOT, prepare=None, entry=None, max_turns=36, budget_s=900):
    dest = root / f"{task}-{layout}" / mode
    if root == ROOT:
        archive(dest)
    dest.mkdir(parents=True)
    if prepare:
        prepare(dest, REPO.parent / "RoboDojo")
    env = dict(
        os.environ,
        PYTHONPATH=str(REPO / "source/src"),
        PYRUALEAN_SAM3_URL="http://127.0.0.1:47821",
        ROBODOJO_MAX_BASH_RETRIES="1",
        OMNI_KIT_ACCEPT_EULA="YES",
    )
    cmd = [
        str(REPO / ".venv/bin/python"),
        "-u",
        *(entry or ["-m", "pyrualean.play"]),
        "--robot",
        "robodojo_xpl_rgb",
        "--arm",
        "cells",
        "--runtime",
        "openai",
        "--primitives",
        "no-vla",
        "--source-root",
        str(REPO.parent / "RoboDojo"),
        "--task",
        task,
        "--seed",
        str(layout),
        "--out",
        str(dest),
        "--model",
        env["PYRUALEAN_MODEL"],
        "--base-url",
        env["PYRUALEAN_BASE_URL"],
        "--api-key-env",
        "OPENAI_API_KEY",
        "--images",
        "on-demand",
        "--feedback",
        "pure",
        "--image-max-side",
        "512",
        "--max-turns",
        str(max_turns),
        "--budget-s",
        str(budget_s),
        "--openai-timeout-s",
        "180",
        "--openai-max-tokens",
        "4096",
        "--openai-nudges",
        "4",
        "--openai-extra-body",
        '{"enable_thinking":false,"chat_template_kwargs":{"enable_thinking":false}}',
        "--general-harness-config",
        str(root / f"config-{mode}.json"),
    ]
    with (dest / "run.log").open("w") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
    cleanup_abandoned(dest)


if __name__ == "__main__":
    protocol = json.loads((ROOT / "protocol.json").read_text())
    cases = [
        (t, l, v)
        for l in protocol["layouts"]
        for t in protocol["tasks"]
        for v in protocol["variants"]
    ]
    for t, l, v in cases:
        folder = ROOT / f"{t}-{l}" / v
        cleanup_abandoned(folder)
        if complete(folder):
            continue
        print("Starting", t, l, v, flush=True)
        for _ in range(3):
            run(t, l, v)
            if complete(folder):
                break
        else:
            print("Unscored after infrastructure retries", t, l, v, flush=True)
    if all(complete(ROOT / f"{t}-{l}" / v) for t, l, v in cases):
        score()
    else:
        sys.exit(1)
