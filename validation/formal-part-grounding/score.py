"""Read official task verdicts for this paired study; keep incomplete pairs visible."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_results(benchmark):
    protocol = json.loads((HERE / "protocol.json").read_text())
    table = []
    seed = protocol["eval_seed"]
    for task in protocol["tasks"]:
        outcomes = {}
        for arm in ("control", "treatment"):
            policy = protocol[arm]
            run = f"part-paired-v1-{task}-{policy}"
            parent = benchmark / "eval_result" / "RoboDojo" / task / policy / "arx_x5"
            files = list(parent.glob(f"{seed}_*/{run}/_result.json"))
            if len(files) > 1:
                raise ValueError(f"Ambiguous official record for {run}")
            outcomes[arm] = {}
            if files:
                for item in json.loads(files[0].read_text())["details"].values():
                    index = int(item["layout_id"])
                    if index in outcomes[arm] or type(item["success"]) is not bool:
                        raise ValueError(f"Invalid verdict in {files[0]}")
                    outcomes[arm][index] = item
        for index in protocol["layouts"]:
            name = f"{task}_{index}.json"
            layout = benchmark / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed) / name
            if (
                hashlib.sha256(layout.read_bytes()).hexdigest()
                != protocol["layout_sha256"][name]
            ):
                raise ValueError(f"Layout changed: {layout}")
            table.append(
                {
                    "task": task,
                    "layout": index,
                    **{k: v.get(index) for k, v in outcomes.items()},
                }
            )
    return table


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("benchmark", type=Path)
    rows = read_results(arg.parse_args().benchmark)
    pairs = [r for r in rows if r["control"] is not None and r["treatment"] is not None]
    print(
        json.dumps(
            {
                "paired": len(pairs),
                "planned": len(rows),
                "paired_successes": {
                    arm: sum(r[arm]["success"] for r in pairs)
                    for arm in ("control", "treatment")
                },
                "trials": rows,
            },
            indent=2,
        )
    )
