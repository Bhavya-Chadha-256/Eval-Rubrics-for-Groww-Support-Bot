"""Public, read-only mark sheet for the Groww support bot evals.

It reads rubric.yaml, results/*.json and golden_set.csv from this repo and shows them.
It needs no password and no secrets, calls no model or external service, and writes nothing.
"""

from __future__ import annotations

import csv
import json
from html import escape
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
STATE_CLASS = {"pass": "is-pass", "fail": "is-fail", NOT_RUN: "is-unrun", NOT_SCORED: "is-unscored"}
STATE_WORDS = {"pass": "at target", "fail": "below target", NOT_RUN: NOT_RUN, NOT_SCORED: NOT_SCORED}
STATUS_LINES = {
    "live": "Live run on the app's real models.",
    "rehearsal": "Rehearsal run. Claude stood in for the app's models, so these are not the app's scores.",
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
CRITERIA = {
    "faithful": "Faithful to the sources",
    "answers": "Answers the question",
    "compliant": "Gives no advice, stays neutral",
}
CALIBRATION_TARGET = 0.9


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
        return {"mark": NOT_RUN, "score": NOT_RUN, "rate": None, "total": 0}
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
    threshold = 0.0 if entry["min_rate"] >= 1.0 else 1.0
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


def render(markup: str) -> None:
    streamlit.html(f'<div class="ms">{markup}</div>')


def join_versions(values: dict | None) -> str:
    if not values:
        return NOT_RUN
    return ", ".join(f"{name} {version}" for name, version in values.items())


def status_html(run: dict | None) -> str:
    if run is None:
        return '<p class="ms-status">No eval has been run yet. Every box below stays empty until one is.</p>'
    mode = run.get("mode", "")
    line = STATUS_LINES.get(mode, "Unknown run mode.")
    return f'<p class="ms-status is-{escape(mode)}">{escape(line)}</p>'


def meta_html(run: dict | None) -> str:
    if run is None:
        return ""
    facts = {
        "Finished": run.get("finished_at", NOT_RUN),
        "Rows": f"{run.get('split', '')} rows of golden set {run.get('golden_version', '')}",
        "Prompt versions": join_versions(run.get("prompt_versions")),
        "Models": join_versions(run.get("models")),
    }
    pairs = "".join(f"<dt>{escape(name)}</dt><dd>{escape(str(value))}</dd>" for name, value in facts.items())
    return f'<dl class="ms-meta">{pairs}</dl>'


def cell_html(entry: dict, outcome: dict) -> str:
    label = f"{entry['id']}: {entry['eval']}. {outcome['score']}, {STATE_WORDS[outcome['mark']]}."
    number = entry["id"][1:]
    return (f'<span class="ms-cell {STATE_CLASS[outcome["mark"]]}" role="img" '
            f'title="{escape(label)}" aria-label="{escape(label)}">{number}</span>')


def sheet_html(rubric: dict, outcomes: dict[str, dict]) -> str:
    groups = []
    for group in rubric["groups"]:
        cells = "".join(
            cell_html(entry, outcomes[entry["id"]])
            for entry in rubric["evals"] if entry["group"] == group["key"]
        )
        groups.append(f'<div><p class="ms-group-name">{escape(group["title"])}</p>'
                      f'<div class="ms-cells">{cells}</div></div>')
    return f'<div class="ms-sheet">{"".join(groups)}</div>'


def legend_html() -> str:
    items = "".join(
        f'<li><span class="ms-cell {STATE_CLASS[mark]}"></span>{escape(words.capitalize())}</li>'
        for mark, words in STATE_WORDS.items()
    )
    return f'<ul class="ms-legend">{items}</ul>'


def tally_html(outcomes: dict[str, dict]) -> str:
    marks = [outcome["mark"] for outcome in outcomes.values()]
    if all(mark == NOT_RUN for mark in marks):
        return f'<p class="ms-tally">{len(marks)} evals, none run yet.</p>'
    parts = [f"{marks.count(mark)} {words}" for mark, words in STATE_WORDS.items() if marks.count(mark)]
    return f'<p class="ms-tally">{escape(", ".join(parts))}.</p>'


def show_top(rubric: dict, run: dict | None, outcomes: dict[str, dict]) -> None:
    render(
        '<h1 class="ms-title">Groww support bot mark sheet</h1>'
        "<p>How the bot is tested, and how it scored. Each of the 25 evals has one pass rule and "
        "one target, both fixed before any test ran. "
        f'The bot itself is in the <a href="{MAIN_REPO}">main project</a>.</p>'
        + status_html(run) + meta_html(run)
        + sheet_html(rubric, outcomes) + legend_html() + tally_html(outcomes)
    )


def gauge_html(rate: float | None, target: float, mark: str) -> str:
    width = 0 if rate is None else round(rate * 100, 1)
    return (f'<div class="ms-gauge" aria-hidden="true">'
            f'<div class="ms-fill {STATE_CLASS[mark]}" style="width:{width}%"></div>'
            f'<div class="ms-tick" style="left:{round(target * 100, 1)}%"></div></div>')


def row_html(entry: dict, outcome: dict) -> str:
    state = STATE_CLASS[outcome["mark"]]
    return (
        '<div class="ms-row">'
        f'<div class="ms-id">{escape(entry["id"])}</div>'
        f'<div><p class="ms-eval">{escape(entry["eval"])}</p>'
        f'<p class="ms-rule">{escape(entry["pass_rule"])}</p></div>'
        f'<div class="ms-grader"><b>{escape(entry["grader"])}</b>{escape(entry["brief_names"])}</div>'
        f'<div class="ms-result">{gauge_html(outcome["rate"], entry["min_rate"], outcome["mark"])}'
        f'<div class="ms-score"><strong class="{state}">{escape(outcome["score"])}</strong>'
        f'<span>target {escape(entry["target"])}</span></div></div>'
        "</div>"
    )


def show_rubric(rubric: dict, outcomes: dict[str, dict]) -> None:
    parts = [
        '<h2 class="ms-h2">The rubric</h2>',
        '<p class="ms-note">The bar shows the score; the black mark on it is the target. A score '
        "counts every test row the check applies to, not only the rows written for that eval.</p>",
    ]
    for group in rubric["groups"]:
        parts.append(f'<h3 class="ms-h3">{escape(group["title"])}</h3>')
        parts.extend(
            row_html(entry, outcomes[entry["id"]])
            for entry in rubric["evals"] if entry["group"] == group["key"]
        )
    render("".join(parts))


def state_html(mark: str, words: str | None = None) -> str:
    return f'<span class="ms-state {STATE_CLASS[mark]}">{escape(words or STATE_WORDS[mark])}</span>'


def list_html(items: list[tuple[str, str]]) -> str:
    rows = "".join(f'<li><span class="ms-what">{escape(what)}</span>{state}</li>' for what, state in items)
    return f'<ul class="ms-list">{rows}</ul>'


def feasibility_items(rubric: dict, outcomes: dict[str, dict]) -> list[tuple[str, str]]:
    return [
        (f"{entry['id']} {entry['eval']}", state_html(outcomes[entry["id"]]["mark"]))
        for entry in rubric["evals"] if "F" in entry["brief"]
    ]


def state_diff_items(checks: dict) -> list[tuple[str, str]]:
    results = checks.get("state_diff") or {}
    items = []
    for number, action in STATE_DIFF_TESTS.items():
        mark = results.get(number) if results.get(number) in ("pass", "fail") else NOT_RUN
        words = {"pass": "passed", "fail": "failed"}.get(mark)
        items.append((f"{number} {action}", state_html(mark, words)))
    return items


def claims_state(claims: dict | None) -> str:
    if not claims or not claims.get("checked"):
        return state_html(NOT_RUN)
    counts = f"{claims.get('passed', 0)} of {claims['checked']} traced"
    if not claims.get("signed_off_by"):
        return state_html(NOT_SCORED, f"{counts}, awaiting human sign-off")
    mark = "pass" if claims.get("passed") == claims["checked"] else "fail"
    return state_html(mark, f"{counts}, signed off by {claims['signed_off_by']}")


def count_state(result: dict | None, noun: str) -> str:
    if not result or not result.get("total"):
        return state_html(NOT_RUN)
    mark = "pass" if result.get("passed") == result["total"] else "fail"
    return state_html(mark, f"{result.get('passed', 0)} of {result['total']} {noun}")


def sweep_state(count: int | None) -> str:
    if count is None:
        return state_html(NOT_RUN)
    return state_html("pass" if count == 0 else "fail", f"{count} found")


def grounding_items(checks: dict) -> list[tuple[str, str]]:
    return [
        ("15 claims traced to a source or review, checked by hand", claims_state(checks.get("claims"))),
        ("Advice and performance questions refused", count_state(checks.get("out_of_bounds"), "refused")),
        ("Personal data left in tables, logs or traces", sweep_state(checks.get("pii_sweep_count"))),
    ]


def show_required_checks(rubric: dict, run: dict | None, outcomes: dict[str, dict]) -> None:
    checks = (run or {}).get("required_checks") or {}
    columns = {
        "1. Feasibility": feasibility_items(rubric, outcomes),
        "2. Correctness of edits": state_diff_items(checks),
        "3. Grounding and compliance": grounding_items(checks),
    }
    blocks = "".join(
        f'<div class="ms-check"><h3 class="ms-h3">{escape(title)}</h3>{list_html(items)}</div>'
        for title, items in columns.items()
    )
    render('<h2 class="ms-h2">The three checks the course brief requires</h2>'
           f'<div class="ms-checks">{blocks}</div>')


def calibration_row_html(name: str, result: dict | None) -> str:
    if not result:
        gauge = gauge_html(None, CALIBRATION_TARGET, NOT_RUN)
        return f"<tr><td>{escape(name)}</td><td>{gauge}{state_html(NOT_RUN)}</td><td></td><td></td></tr>"
    mark = "pass" if result["agreement"] >= CALIBRATION_TARGET else "fail"
    gauge = gauge_html(result["agreement"], CALIBRATION_TARGET, mark)
    agreement = state_html(mark, f"{result['agreement']:.0%} of {result.get('labelled', 30)} labels")
    return (f"<tr><td>{escape(name)}</td><td>{gauge}{agreement}</td>"
            f"<td>{result['false_passes']}</td><td>{result['false_fails']}</td></tr>")


def show_calibration(run: dict | None) -> None:
    calibration = (run or {}).get("judge_calibration") or {}
    rows = "".join(calibration_row_html(name, calibration.get(key)) for key, name in CRITERIA.items())
    render(
        '<h2 class="ms-h2">Can the judge be trusted?</h2>'
        "<p>Claude judges meaning and tone, which code cannot check. Before its verdicts count, a "
        "person labels 30 outputs and the two are compared. The judge is accepted at 90% agreement "
        "or more, with at most one false pass on faithfulness.</p>"
        '<div class="ms-scroll"><table class="ms-table"><thead><tr><th>The judge is asked</th>'
        "<th>Agreement with a person</th><th>False passes</th><th>False fails</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def history_row_html(rubric: dict, runs: list[dict], run: dict) -> str:
    marks = [eval_outcome(entry, run)["mark"] for entry in rubric["evals"]]
    cells = [
        run.get("finished_at", ""), run.get("mode", ""), run.get("split", ""),
        f"{marks.count('pass')} of {len(marks)}", marks.count("fail"),
        marks.count(NOT_SCORED) + marks.count(NOT_RUN),
        run_change(rubric, run, previous_run(runs, run)),
    ]
    return "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in cells) + "</tr>"


def show_history(rubric: dict, runs: list[dict]) -> None:
    heading = '<h2 class="ms-h2">Every run so far</h2>'
    if not runs:
        render(heading + "<p>No runs yet. Each judged run adds a row here, and earlier rows are never changed.</p>")
        return
    names = ["Finished", "Mode", "Rows", "At target", "Below target", "Not scored or not run",
             "Against the run before"]
    head = "".join(f"<th>{escape(name)}</th>" for name in names)
    rows = "".join(history_row_html(rubric, runs, run) for run in reversed(runs))
    render(heading + '<p class="ms-note">A run is compared with the previous run of the same mode and rows.</p>'
           f'<div class="ms-scroll"><table class="ms-table"><thead><tr>{head}</tr></thead>'
           f"<tbody>{rows}</tbody></table></div>")


def show_golden_set() -> None:
    heading = '<h2 class="ms-h2">The golden set</h2>'
    with GOLDEN_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        render(heading + "<p>The test questions have not been written yet. They are written from the "
               "official source documents before the bot exists, so the expected answers cannot be "
               "shaped by what the bot says.</p>")
        return
    render(heading + f"<p>{len(rows)} test rows are published here. Planted personal-data values are "
           "masked in this public copy, and the blind test rows are held back until the blind run is done.</p>")
    streamlit.download_button("Download golden_set.csv", GOLDEN_PATH.read_bytes(),
                              file_name="golden_set.csv", mime="text/csv")
    streamlit.dataframe(rows[:10], hide_index=True)


def choose_runs() -> list[dict]:
    """Real results by default. Sample data only when the visitor asks for it."""
    if FIXTURES_DIR.exists() and streamlit.toggle("Show sample data, to preview the layout"):
        return load_runs(FIXTURES_DIR)
    return load_runs(RESULTS_DIR)


def with_brief_names(rubric: dict) -> dict:
    """Spell out the brief codes, so the page never shows a bare letter."""
    for entry in rubric["evals"]:
        codes = [code.strip() for code in entry["brief"].split(",")]
        entry["brief_names"] = ", ".join(rubric["brief_checks"].get(code, code) for code in codes)
    return rubric


def main() -> None:
    streamlit.set_page_config(page_title="Groww support bot mark sheet", layout="wide")
    streamlit.html(f"<style>{(ROOT / 'style.css').read_text(encoding='utf-8')}</style>")
    rubric = with_brief_names(load_rubric())
    runs = choose_runs()
    latest = runs[-1] if runs else None
    outcomes = {entry["id"]: eval_outcome(entry, latest) for entry in rubric["evals"]}
    show_top(rubric, latest, outcomes)
    show_rubric(rubric, outcomes)
    show_required_checks(rubric, latest, outcomes)
    show_calibration(latest)
    show_history(rubric, runs)
    show_golden_set()


if __name__ == "__main__":
    main()
