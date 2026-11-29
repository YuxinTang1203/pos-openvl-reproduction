#!/usr/bin/env python3
"""Score online slip alarms against simulated cap motion during rack corrections."""
import argparse
import json
from pathlib import Path

TRUE_SLIP_MM = 5.
OLD_VARIANT = "wrist_tip"
CAP_VARIANT = "wrist_cap"


def score(row, path):
    variant = row["variant"]
    recovery = row.get("recovery") or {}
    alignment = recovery.get("alignment") or {}
    truth = row["rack_approach_truth"]
    first = alignment.get("first_descent") or {}
    checks = {
        (check["before_step"], check["after_step"]): check
        for check in alignment.get("cap_slip_checks", [])
    }
    old_scans = alignment.get("scans", [])
    injection = row.get("slip_injection") or {}
    events = []
    for index, move in enumerate(truth):
        if not move["reached"] or move["blocked"]:
            continue
        steps = (move["before"]["recorded_step"], move["after"]["recorded_step"])
        check = None
        alarm = False
        observed = None
        if variant == CAP_VARIANT:
            check = checks[steps]
            alarm = check["status"] == "slipped"
            observed = check["status"]
        elif first.get("iteration") == index and first.get("status") == "slipped":
            alarm, observed = True, "first_descent_tip_or_axis"
        elif first.get("iteration") == index and first.get("status") == "first_descent_measurement_unavailable":
            observed = first["status"]
        elif index + 1 < len(old_scans):
            estimate = old_scans[index + 1].get("tip_slip_since_correction_m")
            if estimate is not None:
                alarm, observed = estimate > .012, "next_scan_tip"
        if variant == OLD_VARIANT and observed is None and first.get("iteration") == index:
            observed = first["status"]
        true_slip = move["cap_drift_mm"] > TRUE_SLIP_MM
        protective_stop = observed == "first_descent_measurement_unavailable"
        events.append({
            "correction_index": index, "recorded_steps": steps,
            "native_steps": [move["before"]["step"], move["after"]["step"]],
            "commanded_descent": move["commanded_descent"],
            "slip_injection": steps[1] == injection.get("recorded_step"),
            "cap_drift_mm": move["cap_drift_mm"], "tip_drift_mm": move["tip_drift_mm"],
            "axis_drift_deg": move["axis_drift_deg"], "true_slip": true_slip,
            "alarm": alarm, "protective_stop": protective_stop,
            "continued_after_correction": index + 1 < len(truth) or alignment.get("descent") is not None,
            "observed": observed, "cap_check": check,
        })

    return {"layout": row["layout"], "variant": variant, "raw_results": str(path),
            "inserted": row["inserted"], "stop_reason": row["stop_reason"],
            "approach_corrections": events, "executed_corrections": len(truth),
            "slip_injection": row.get("slip_injection"),
            "first_descent_check_status": first.get("status"),
            "official_single_tube_checks": row.get("official_single_tube_checks")}


def summarize(trials, variant):
    rows = [row for row in trials if row["variant"] == variant]
    events = [event for row in rows for event in row["approach_corrections"]]
    positives = [event for event in events if event["true_slip"]]
    false_stops = sum(event["alarm"] and not event["true_slip"] for event in events)
    misses = sum(not event["alarm"] for event in positives)
    return {
        "variant": variant, "episodes": len(rows), "inserted": sum(row["inserted"] for row in rows),
        "corrections_scored": len(events), "true_slips": len(positives),
        "confirmed_true_slips": len(positives) - misses, "missed_true_slips": misses,
        "miss_rate": misses / len(positives) if positives else None, "false_slip_stops": false_stops,
        "false_protective_stops": sum(event["protective_stop"] and not event["true_slip"] for event in events),
        "unconfirmed_true_slip_protective_stops": sum(event["protective_stop"] for event in positives),
        "continued_after_unconfirmed_true_slips": sum(
            event["continued_after_correction"] and not event["alarm"] for event in positives
        ),
        "stable_corrections": len(events) - len(positives),
        "max_truth_cap_drift_mm": max((event["cap_drift_mm"] for event in events), default=None),
        "episodes_reaching_approach": sum(bool(row["approach_corrections"]) for row in rows),
    }


def summarize_injections(trials, variant, dose):
    rows = [row for row in trials if row["variant"] == variant
            and row["slip_injection"]["requested_mm"] == dose]
    events = [event for row in rows for event in row["approach_corrections"] if event["slip_injection"]]
    positives = [event for event in events if event["true_slip"]]
    misses = sum(not event["alarm"] for event in positives)
    return {
        "variant": variant, "requested_mm": dose, "episodes": len(rows),
        "inserted": sum(row["inserted"] for row in rows), "injections_scored": len(events),
        "truth_cap_drift_mm": [event["cap_drift_mm"] for event in events],
        "true_slips": len(positives), "missed_true_slips": misses,
        "false_slip_stops": sum(event["alarm"] and not event["true_slip"] for event in events),
        "protective_stops": sum(event["protective_stop"] for event in events),
        "external_view_checks": sum(bool((event.get("cap_check") or {}).get("confirmation")) for event in events),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    root = args.runs.resolve()
    paths = sorted([*root.glob("layout-*/*/results.json"), *root.glob("dose-*/layout-*/**/results.json")])
    trials = [
        score(row, path.relative_to(root))
        for path in paths for row in json.loads(path.read_text())
        if row["variant"] in {OLD_VARIANT, CAP_VARIANT}
    ]
    summary = {
        "scope": "Single target tube through official depth, rack support, and upright checks after release.",
        "truth": "Simulated cap-centre displacement relative to holder immediately across each reached rack correction.",
        "true_slip_threshold_mm": TRUE_SLIP_MM,
        "groups": [summarize(trials, mode) for mode in (OLD_VARIANT, CAP_VARIANT)],
        "trials": trials,
    }
    controlled = [row for row in trials if row["slip_injection"] is not None]
    if controlled:
        doses = sorted({row["slip_injection"]["requested_mm"] for row in controlled})
        summary["injection_results"] = [
            summarize_injections(controlled, mode, dose) for dose in doses for mode in (OLD_VARIANT, CAP_VARIANT)
        ]
        print(json.dumps(summary["injection_results"], indent=2))
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["groups"], indent=2))


if __name__ == "__main__":
    main()
