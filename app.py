"""Public, read-only scoreboard for the Groww support bot evals.

It reads rubric.yaml, results/*.json and golden_set.csv from this repo and shows them.
It needs no password and no secrets, calls no model or external service, and writes nothing.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import streamlit
import yaml

ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
FIXTURES_DIR = ROOT / "fixtures"
GOLDEN_PATH = ROOT / "golden_set.csv"
MAIN_REPO = "https://github.com/Bhavya-Chadha-256/Multi-Agentic-RAG-Bot-for-Groww"

NOT_RUN = "not run yet"
NOT_SCORED = "not scored"
MARKS = {"pass": "✅ pass", "fail": "❌ fail", NOT_RUN: "⏳ not run yet", NOT_SCORED: "❔ not scored"}
MODE_NOTES = {
    "live": "Live run on the app's real models.",
    "rehearsal": "Rehearsal run: Claude stood in for the app's models. These are not the app's scores.",
    "fixture": "Sample data, made up to show the layout. No eval produced these numbers.",
}
STATE_DIFF_TESTS = {
    "2.1": "Edit and approve a draft",
    "2.2": "Approve one action",
    "2.3": "Reject a draft",
    "2.4": "Approve a pulse",
    "2.5": "Approve an explainer",
    "2.6": "Regenerate a pulse with pending actions",
    "2.7": "Run the same action twice",
    "2.8": "Reject an action",
}
CRITERIA = ("faithful", "answers", "compliant")


def load_rubric() -> dict:
    return yaml.safe_load((ROOT / "rubric.yaml").read_text(encoding="utf-8"))


def load_runs(folder: Path) -> list[dict]:
    """Return every run in the folder, oldest first."""
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))]
    return sorted(runs, key=lambda run: run.get("finished_at", ""))


def eval_outcome(entry: dict, run: dict | None) -> dict:
    """Work out one eval's mark and score text for a run. Never returns a blank or a default pass."""
    result = ((run or {}).get("evals") or {}).get(entry["id"]) or {}
    total = result.get("total") or 0
    if total == 0:
        return {"mark": NOT_RUN, "score": "", "rate": None, "total": 0}
    if "judge" in entry["grader"].lower() and result.get("judge_missing", 0) > 0:
        missing = result["judge_missing"]
        return {"mark": NOT_SCORED, "score": f"{missing} judge verdict(s) missing", "rate": None, "total": total}
    rate = result.get("passed", 0) / total
    mark = "pass" if rate >= entry["min_rate"] else "fail"
    return {"mark": mark, "score": f"{result.get('passed', 0)} of {total} ({rate:.0%})", "rate": rate, "total": total}


def eval_change(entry: dict, now: dict, before: dict) -> str:
    """Compare one eval across two runs: improved, regressed or within noise."""
    if now["rate"] is None or before["rate"] is None:
        return "within noise"
    rows_changed = (now["rate"] - before["rate"]) * now["total"]
    zero_tolerance = entry["min_rate"] >= 1.0
    threshold = 0.0 if zero_tolerance else 1.0
    if rows_changed > threshold:
        return "improved"
    if rows_changed < -threshold:
        return "regressed"
    return "within noise"


def run_change(rubric: dict, run: dict, previous: dict | None) -> str:
    """Compare a run with the previous run of the same mode and split."""
    if previous is None:
        return "first run"
    changes = {
        eval_change(entry, eval_outcome(entry, run), eval_outcome(entry, previous))
        for entry in rubric["evals"]
    }
    if "regressed" in changes:
        return "regressed"
    return "improved" if "improved" in changes else "within noise"


def previous_run(runs: list[dict], run: dict) -> dict | None:
    earlier = [
        other for other in runs
        if other.get("finished_at", "") < run.get("finished_at", "")
        and other.get("mode") == run.get("mode")
        and other.get("split") == run.get("split")
    ]
    return earlier[-1] if earlier else None


def join_versions(values: dict | None) -> str:
    if not values:
        return NOT_RUN
    return ", ".join(f"{name}: {version}" for name, version in values.items())


def show_header(run: dict | None) -> None:
    streamlit.title("Groww support bot: eval rubric and results")
    streamlit.caption(f"Public, read-only results for the [main project]({MAIN_REPO}).")
    if run is None:
        streamlit.info("No eval has been run yet. Every eval below shows “not run yet”.")
        return
    note = MODE_NOTES.get(run.get("mode"), "Unknown run mode.")
    if run.get("mode") == "live":
        streamlit.success(note)
    else:
        streamlit.warning(note)
    columns = streamlit.columns(3)
    columns[0].metric("Last updated", run.get("finished_at", NOT_RUN))
    columns[1].metric("Golden set version", run.get("golden_version", NOT_RUN))
    columns[2].metric("Rows", f"{run.get('split', '')} · {run.get('mode', '')}")
    streamlit.write(f"**Prompt versions:** {join_versions(run.get('prompt_versions'))}")
    streamlit.write(f"**Models:** {join_versions(run.get('models'))}")


def rubric_rows(rubric: dict, group_key: str, run: dict | None) -> list[dict]:
    rows = []
    for entry in rubric["evals"]:
        if entry["group"] != group_key:
            continue
        outcome = eval_outcome(entry, run)
        rows.append({
            "ID": entry["id"], "Eval": entry["eval"], "Brief": entry["brief"],
            "Grader": entry["grader"], "Pass rule": entry["pass_rule"], "Target": entry["target"],
            "Latest score": outcome["score"] or MARKS[outcome["mark"]], "Result": MARKS[outcome["mark"]],
        })
    return rows


def show_rubric(rubric: dict, run: dict | None) -> None:
    streamlit.header("Rubric")
    legend = "; ".join(f"{code} = {name}" for code, name in rubric["brief_checks"].items())
    streamlit.caption(f"Brief column: {legend}. A score counts every row the check applies to.")
    for group in rubric["groups"]:
        streamlit.subheader(group["title"])
        streamlit.dataframe(rubric_rows(rubric, group["key"], run), hide_index=True)


def count_text(result: dict | None) -> str:
    if not result or not result.get("total"):
        return MARKS[NOT_RUN]
    mark = "pass" if result.get("passed") == result["total"] else "fail"
    return f"{result.get('passed', 0)} of {result['total']} · {MARKS[mark]}"


def claims_text(claims: dict | None) -> str:
    if not claims or not claims.get("checked"):
        return MARKS[NOT_RUN]
    counts = f"{claims.get('passed', 0)} of {claims['checked']} claims traced to a source"
    if not claims.get("signed_off_by"):
        return f"{counts} · awaiting human sign-off"
    return f"{counts} · signed off by {claims['signed_off_by']} on {claims.get('signed_off_at', 'unknown date')}"


def feasibility_text(rubric: dict, run: dict | None) -> str:
    marks = [eval_outcome(entry, run)["mark"] for entry in rubric["evals"] if "F" in entry["brief"]]
    if all(mark == NOT_RUN for mark in marks):
        return MARKS[NOT_RUN]
    return f"{marks.count('pass')} of {len(marks)} feasibility evals at target"


def show_required_checks(rubric: dict, run: dict | None) -> None:
    streamlit.header("Required checks")
    checks = (run or {}).get("required_checks") or {}
    streamlit.subheader("1. Feasibility")
    streamlit.write(feasibility_text(rubric, run))

    streamlit.subheader("2. Correctness of edits")
    state_diff = checks.get("state_diff") or {}
    rows = [
        {"Test": number, "Action": action, "Result": MARKS.get(state_diff.get(number), MARKS[NOT_RUN])}
        for number, action in STATE_DIFF_TESTS.items()
    ]
    streamlit.dataframe(rows, hide_index=True)

    streamlit.subheader("3. Grounding and compliance")
    sweep = checks.get("pii_sweep_count")
    sweep_text = MARKS[NOT_RUN] if sweep is None else f"{sweep} match(es) · {MARKS['pass' if sweep == 0 else 'fail']}"
    streamlit.dataframe([
        {"Check": "15-claim grounding sample", "Result": claims_text(checks.get("claims"))},
        {"Check": "Out-of-bounds questions refused", "Result": count_text(checks.get("out_of_bounds"))},
        {"Check": "Personal data sweep", "Result": sweep_text},
    ], hide_index=True)


def show_calibration(run: dict | None) -> None:
    streamlit.header("Judge calibration")
    streamlit.caption("The LLM judge is trusted only when it agrees with human labels on 30 outputs: "
                      "90% agreement or more, with at most 1 false pass on Faithful.")
    calibration = (run or {}).get("judge_calibration") or {}
    rows = []
    for criterion in CRITERIA:
        result = calibration.get(criterion)
        rows.append({
            "Criterion": criterion.capitalize(),
            "Agreement": f"{result['agreement']:.0%}" if result else NOT_RUN,
            "False passes": result["false_passes"] if result else NOT_RUN,
            "False fails": result["false_fails"] if result else NOT_RUN,
        })
    streamlit.dataframe(rows, hide_index=True)


def history_row(rubric: dict, runs: list[dict], run: dict) -> dict:
    marks = [eval_outcome(entry, run)["mark"] for entry in rubric["evals"]]
    return {
        "Date": run.get("finished_at", ""), "Run": run.get("run_id", ""),
        "Mode": run.get("mode", ""), "Split": run.get("split", ""),
        "At target": f"{marks.count('pass')} of {len(marks)}",
        "Below target": marks.count("fail"), "Not scored": marks.count(NOT_SCORED),
        "Not run": marks.count(NOT_RUN),
        "Versus previous run": run_change(rubric, run, previous_run(runs, run)),
    }


def show_history(rubric: dict, runs: list[dict]) -> None:
    streamlit.header("Run history")
    if not runs:
        streamlit.write(MARKS[NOT_RUN])
        return
    streamlit.caption("Each run is compared with the previous run of the same mode and split.")
    rows = [history_row(rubric, runs, run) for run in reversed(runs)]
    streamlit.dataframe(rows, hide_index=True)


def show_golden_set() -> None:
    streamlit.header("Golden set")
    with GOLDEN_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        streamlit.write("The golden set has not been written yet. It is written once the source "
                        "documents are indexed, before the agents exist.")
        return
    streamlit.caption(f"{len(rows)} rows published. Planted personal-data values are masked in this "
                      "public copy, and blind test rows are withheld until the blind run is done.")
    streamlit.download_button("Download golden_set.csv", GOLDEN_PATH.read_bytes(),
                              file_name="golden_set.csv", mime="text/csv")
    streamlit.dataframe(rows[:10], hide_index=True)


def choose_runs() -> list[dict]:
    """Real results by default. Sample data only when the visitor asks for it."""
    if FIXTURES_DIR.exists() and streamlit.toggle("Show sample data (layout preview only)"):
        return load_runs(FIXTURES_DIR)
    return load_runs(RESULTS_DIR)


def main() -> None:
    streamlit.set_page_config(page_title="Groww support bot evals", layout="wide")
    rubric = load_rubric()
    runs = choose_runs()
    latest = runs[-1] if runs else None
    show_header(latest)
    show_rubric(rubric, latest)
    show_required_checks(rubric, latest)
    show_calibration(latest)
    show_history(rubric, runs)
    show_golden_set()


if __name__ == "__main__":
    main()
