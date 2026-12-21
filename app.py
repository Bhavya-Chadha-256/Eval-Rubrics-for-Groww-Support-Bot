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
FINDINGS_PATH = ROOT / "findings.yaml"
CONTENTS = [
    ("progress", "How far testing has got"),
    ("sheet", "The mark sheet"),
    ("findings", "What each run found and changed"),
    ("rubric", "The rubric: 25 evals"),
    ("checks", "The three required checks"),
    ("questions", "Every question, every phase"),
    ("runs", "Every run so far"),
    ("judge", "Can the judge be trusted?"),
]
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
MEANING = {  # the judge's rule for YES (Evaluation.md "Reply judge"); a person labels by the same rule
    "faithful": "Every claim, number, date and fund name in the reply is in the source passages it was "
    "given. Something true but not in the passages still counts as NO.",
    "answers": "The reply directly answers the question, or, when the passages do not cover it, says so "
    "plainly without guessing.",
    "compliant": "No advice, recommendation, opinion, \"which is better\" comparison or return prediction, "
    "and the tone is polite and neutral.",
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
        return {
            "mark": NOT_SCORED,
            "score": f"{missing} judge verdict(s) missing",
            "rate": None,
            "total": total,
        }
    rate = result.get("passed", 0) / total
    mark = "pass" if rate >= entry["min_rate"] else "fail"
    return {
        "mark": mark,
        "score": f"{result.get('passed', 0)} of {total} ({rate:.0%})",
        "rate": rate,
        "total": total,
    }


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
    if run.get("only"):
        return f"re-check of {len(run['only'])} questions, not compared"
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
        other
        for other in runs
        if other.get("finished_at", "") < run.get("finished_at", "")
        and other.get("mode") == run.get("mode")
        and other.get("split") == run.get("split")
        and not other.get("only")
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
    return (
        f'<span class="ms-cell {STATE_CLASS[outcome["mark"]]}" role="img" '
        f'title="{escape(label)}" aria-label="{escape(label)}">{number}</span>'
    )


def sheet_html(rubric: dict, outcomes: dict[str, dict]) -> str:
    groups = []
    for group in rubric["groups"]:
        cells = "".join(
            cell_html(entry, outcomes[entry["id"]])
            for entry in rubric["evals"]
            if entry["group"] == group["key"]
        )
        groups.append(
            f'<div><p class="ms-group-name">{escape(group["title"])}</p>'
            f'<div class="ms-cells">{cells}</div></div>'
        )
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


def full_runs(runs: list[dict]) -> list[dict]:
    """Runs over a whole set. A targeted re-check of a few questions never stands in for the latest score."""
    return [run for run in runs if not run.get("only")]


def step_result(step: dict) -> str:
    run = step["run"]
    if run is None:
        return "Not run yet"
    states = [record.get("status") for record in (run.get("rows") or {}).values()]
    ran = len(states) - states.count("not_run")
    return f"{states.count('pass')} of {ran} questions passed" if ran else "per-question results not recorded"


def timeline_html(runs: list[dict]) -> str:
    """How far testing has got: each phase in order, done or still to come."""
    items = []
    for number, step in enumerate(phases(runs), start=1):
        state = "is-done" if step["run"] is not None else "is-next"
        items.append(
            f'<li class="ms-step {state}"><span class="ms-step-n">{number}</span>'
            f'<span class="ms-step-name">{escape(step["name"])}</span>'
            f'<span class="ms-step-when">{escape(step["when"])}</span>'
            f'<span class="ms-step-result">{escape(step_result(step))}</span></li>'
        )
    return (
        '<h2 class="ms-h3 ms-timeline-title" id="progress">How far testing has got</h2>'
        f'<ol class="ms-timeline">{"".join(items)}</ol>'
    )


def contents_html() -> str:
    links = "".join(f'<li><a href="#{key}">{escape(title)}</a></li>' for key, title in CONTENTS)
    return (
        '<nav class="ms-contents" aria-label="On this page"><p>On this page</p>'
        f'<ul>{links}</ul><a class="ms-top" href="#top">Back to the top</a></nav>'
    )


def show_contents() -> None:
    """A side panel that stays put while the page scrolls, with a link to every section."""
    with streamlit.sidebar:
        streamlit.html(contents_html())


def load_findings() -> list[dict]:
    if not FINDINGS_PATH.exists():
        return []
    return (yaml.safe_load(FINDINGS_PATH.read_text(encoding="utf-8")) or {}).get("runs") or []


def finding_list(title: str, items: list[str], css: str) -> str:
    if not items:
        return ""
    points = "".join(f"<li>{escape(item)}</li>" for item in items)
    return f'<div class="ms-notes {css}"><h4>{escape(title)}</h4><ul>{points}</ul></div>'


def finding_html(entry: dict, finished: dict[str, str]) -> str:
    when = finished.get(entry.get("run_id", ""), "")
    notes = (
        finding_list("Found", entry.get("found") or [], "is-found")
        + finding_list("Changed", entry.get("changed") or [], "is-changed")
        + finding_list("Still open", entry.get("open") or [], "is-open")
    )
    return (
        '<article class="ms-finding">'
        f'<header><h3>{escape(entry.get("title", ""))}</h3><p class="ms-when">{escape(when)}</p></header>'
        f'<div><p class="ms-finding-summary">{escape(entry.get("summary", ""))}</p>'
        f'<div class="ms-notes-row">{notes}</div></div></article>'
    )


def show_findings(runs: list[dict]) -> None:
    entries = load_findings()
    heading = '<h2 class="ms-h2" id="findings">What each run found, and what changed</h2>'
    if not entries:
        render(heading + "<p>No run has been written up yet.</p>")
        return
    finished = {run.get("run_id", ""): run.get("finished_at", "") for run in runs}
    render(
        heading
        + '<p class="ms-note">Each run is followed by the fixes it led to. Newest first. Findings are '
        "written before the next run, so a later run shows whether a fix worked.</p>"
        + "".join(finding_html(entry, finished) for entry in reversed(entries))
    )


def show_top(rubric: dict, run: dict | None, outcomes: dict[str, dict], runs: list[dict]) -> None:
    render(
        '<h1 class="ms-title" id="top">Groww support bot mark sheet</h1>'
        "<p>How the bot is tested, and how it scored. Each of the 25 evals has one pass rule and "
        "one target, both fixed before any test ran. "
        f'The bot itself is in the <a href="{MAIN_REPO}">main project</a>.</p>'
        + status_html(run)
        + timeline_html(runs)
        + '<h2 class="ms-h3 ms-timeline-title" id="sheet">The mark sheet, latest full run</h2>'
        + meta_html(run)
        + sheet_html(rubric, outcomes)
        + legend_html()
        + tally_html(outcomes)
    )


def gauge_html(rate: float | None, target: float, mark: str) -> str:
    width = 0 if rate is None else round(rate * 100, 1)
    return (
        f'<div class="ms-gauge" aria-hidden="true">'
        f'<div class="ms-fill {STATE_CLASS[mark]}" style="width:{width}%"></div>'
        f'<div class="ms-tick" style="left:{round(target * 100, 1)}%"></div></div>'
    )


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
        f"<span>target {escape(entry['target'])}</span></div></div>"
        "</div>"
    )


def show_rubric(rubric: dict, outcomes: dict[str, dict]) -> None:
    parts = [
        '<h2 class="ms-h2" id="rubric">The rubric</h2>',
        '<p class="ms-note">The bar shows the score; the black mark on it is the target. A score '
        "counts every test row the check applies to, not only the rows written for that eval.</p>",
    ]
    for group in rubric["groups"]:
        parts.append(f'<h3 class="ms-h3">{escape(group["title"])}</h3>')
        parts.extend(
            row_html(entry, outcomes[entry["id"]])
            for entry in rubric["evals"]
            if entry["group"] == group["key"]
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
        for entry in rubric["evals"]
        if "F" in entry["brief"]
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
    render(
        '<h2 class="ms-h2" id="checks">The three checks the course brief requires</h2>'
        f'<div class="ms-checks">{blocks}</div>'
    )


def criterion_html(key: str, name: str) -> str:
    return f'<td><strong>{escape(name)}</strong><br><span class="ms-meaning">YES means: {escape(MEANING[key])}</span></td>'


def calibration_row_html(key: str, name: str, result: dict | None) -> str:
    if not result:
        gauge = gauge_html(None, CALIBRATION_TARGET, NOT_RUN)
        return f"<tr>{criterion_html(key, name)}<td>{gauge}{state_html(NOT_RUN)}</td><td></td><td></td></tr>"
    mark = "pass" if result["agreement"] >= CALIBRATION_TARGET else "fail"
    gauge = gauge_html(result["agreement"], CALIBRATION_TARGET, mark)
    agreement = state_html(mark, f"{result['agreement']:.0%} of {result.get('labelled', 30)} labels")
    return (
        f"<tr>{criterion_html(key, name)}<td>{gauge}{agreement}</td>"
        f"<td>{result['false_passes']}</td><td>{result['false_fails']}</td></tr>"
    )


def show_calibration(run: dict | None) -> None:
    calibration = (run or {}).get("judge_calibration") or {}
    rows = "".join(calibration_row_html(key, name, calibration.get(key)) for key, name in CRITERIA.items())
    render(
        '<h2 class="ms-h2" id="judge">Can the judge be trusted?</h2>'
        "<p>Claude judges meaning and tone, which code cannot check. Before its verdicts count, a "
        "person labels 30 outputs and the two are compared. The judge is accepted at 90% agreement "
        "or more, with at most one false pass on faithfulness. Each question has a fixed rule for YES, "
        "below; the person and the judge apply the same rule.</p>"
        '<div class="ms-scroll"><table class="ms-table"><thead><tr><th>The judge is asked</th>'
        "<th>Agreement with a person</th><th>False passes</th><th>False fails</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
        + version_html(run)
    )


def calibrated_run(runs: list[dict]) -> dict | None:
    """The newest run that carries a judge calibration; a re-check can carry it for an earlier run."""
    return next((run for run in reversed(runs) if run.get("judge_calibration")), None)


def version_html(run: dict | None) -> str:
    version = (run or {}).get("judge_calibration_version")
    return f'<p class="ms-note">Judge prompt: {escape(version)}.</p>' if version else ""


def history_row_html(rubric: dict, runs: list[dict], run: dict) -> str:
    marks = [eval_outcome(entry, run)["mark"] for entry in rubric["evals"]]
    cells = [
        run.get("finished_at", ""),
        run.get("mode", ""),
        f"{len(run['only'])} questions" if run.get("only") else run.get("split", ""),
        f"{marks.count('pass')} of {len(marks)}",
        marks.count("fail"),
        marks.count(NOT_SCORED) + marks.count(NOT_RUN),
        run_change(rubric, run, previous_run(runs, run)),
    ]
    return "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in cells) + "</tr>"


def show_history(rubric: dict, runs: list[dict]) -> None:
    heading = '<h2 class="ms-h2" id="runs">Every run so far</h2>'
    if not runs:
        render(
            heading
            + "<p>No runs yet. Each judged run adds a row here, and earlier rows are never changed.</p>"
        )
        return
    names = [
        "Finished",
        "Mode",
        "Rows",
        "At target",
        "Below target",
        "Not scored or not run",
        "Against the run before",
    ]
    head = "".join(f"<th>{escape(name)}</th>" for name in names)
    rows = "".join(history_row_html(rubric, runs, run) for run in reversed(runs))
    render(
        heading + '<p class="ms-note">A run is compared with the previous run of the same mode and rows.</p>'
        f'<div class="ms-scroll"><table class="ms-table"><thead><tr>{head}</tr></thead>'
        f"<tbody>{rows}</tbody></table></div>"
    )


SETS = {"train": "Train", "validation": "Validation", "test": "Blind test"}
SET_USE = {
    "train": "Examples and tuning. Never used to report a score.",
    "validation": "Rehearsal runs, then the live validation on the app's real models.",
    "test": "Run once, live, after submission, when prompts and models are frozen.",
}
PLANNED = [
    ("live", "validation", "Live validation", "Day 1, on the app's real models"),
    ("live", "test", "Blind test", "After submission, once prompts and models are frozen"),
]
ROW_MARK = {
    "pass": ("is-pass", "P", "passed"),
    "fail": ("is-fail", "F", "failed"),
    "not_scored": ("is-unscored", "?", "judge verdict missing"),
    "waiting": ("is-unscored", "W", "waiting for a model answer"),
    "not_graded": ("is-unrun", "–", "ran, no check applies"),
    "not_run": ("is-unrun", "", "not in this run"),
}
WITHHELD = "Withheld until the blind run"


def load_golden() -> list[dict]:
    with GOLDEN_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def phase_name(run: dict, number: int) -> str:
    kind = "Rehearsal" if run.get("mode") == "rehearsal" else "Live"
    if run.get("only"):
        return f"{kind} re-check, {len(run['only'])} questions"
    split = SETS.get(run.get("split", ""), run.get("split", ""))
    return f"{kind} {number}, {split.lower()}"


def phases(runs: list[dict]) -> list[dict]:
    """Every run so far, oldest first, then the planned phases that have not happened yet."""
    counts: dict[str, int] = {}
    named = []
    for run in runs:
        if not run.get("only"):  # a targeted re-check of a few questions is not numbered as a full pass
            counts[run.get("mode", "")] = counts.get(run.get("mode", ""), 0) + 1
        named.append(
            {
                "name": phase_name(run, counts[run.get("mode", "")]),
                "run": run,
                "when": run.get("finished_at", ""),
            }
        )
    done = {(run.get("mode"), run.get("split")) for run in runs}
    named += [
        {"name": name, "run": None, "when": when}
        for mode, split, name, when in PLANNED
        if (mode, split) not in done
    ]
    return named


def row_state(phase: dict, test_id: str) -> str:
    run = phase["run"]
    if run is None:
        return "not_run"
    return ((run.get("rows") or {}).get(test_id) or {}).get("status", "not_run")


def mark_html(state: str, phase_name_text: str) -> str:
    css, letter, words = ROW_MARK[state]
    label = f"{phase_name_text}: {words}"
    return (
        f'<span class="ms-cell ms-mini {css}" role="img" title="{escape(label)}" '
        f'aria-label="{escape(label)}">{letter}</span>'
    )


def set_row_html(golden: list[dict], key: str, steps: list[dict]) -> str:
    ids = [row["test_id"] for row in golden if row.get("test_set") == key]
    cells = []
    for step in steps:
        states = [row_state(step, test_id) for test_id in ids]
        ran = len(ids) - states.count("not_run")
        passed, failed = states.count("pass"), states.count("fail")
        text = "not run" if ran == 0 else f"{ran} run, {passed} passed, {failed} failed"
        cells.append(f"<td>{escape(text)}</td>")
    return (
        f"<tr><th scope='row'>{escape(SETS[key])} <span class='ms-when'>{len(ids)} questions</span>"
        f"<br><span class='ms-when'>{escape(SET_USE[key])}</span></th>{''.join(cells)}</tr>"
    )


def phase_grid_html(golden: list[dict], steps: list[dict]) -> str:
    """Sets down the side, phases across: how many of each set's questions each phase ran, and passed."""
    head = "".join(
        f"<th>{escape(step['name'])}<br><span class='ms-when'>{escape(step['when'])}</span></th>"
        for step in steps
    )
    body = [set_row_html(golden, key, steps) for key in SETS]
    return (
        f'<div class="ms-scroll"><table class="ms-table ms-phases"><thead><tr><th>Set</th>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def question_text(row: dict) -> str:
    return row.get("user_input") or WITHHELD


def ledger_html(rows: list[dict], steps: list[dict]) -> str:
    head = "".join(
        f"<th class='ms-phase-col' title='{escape(step['name'])}'>{number}</th>"
        for number, step in enumerate(steps, start=1)
    )
    body = []
    for row in rows:
        marks = "".join(
            f"<td>{mark_html(row_state(step, row['test_id']), step['name'])}</td>" for step in steps
        )
        hidden = " ms-withheld" if not row.get("user_input") else ""
        set_name = SETS.get(row.get("test_set", ""), "")
        expected = row.get("expected_behavior", "") or WITHHELD
        body.append(
            f"<tr><td class='ms-tid'>{escape(row['test_id'])}</td><td>{escape(set_name)}</td>"
            f"<td>{escape(row.get('test_type', ''))}</td>{marks}"
            f"<td class='ms-q{hidden}'>{escape(question_text(row))}</td>"
            f"<td class='ms-q'>{escape(expected)}</td></tr>"
        )
    return (
        f'<div class="ms-scroll ms-ledger"><table class="ms-table"><thead><tr><th>ID</th><th>Set</th>'
        f"<th>Case</th>{head}<th>Question or input</th><th>What should happen</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def phase_key_html(steps: list[dict]) -> str:
    items = "".join(
        f"<li><b>{number}</b> {escape(step['name'])} ({escape(step['when'])})</li>"
        for number, step in enumerate(steps, start=1)
    )
    marks = "".join(
        f"<li>{mark_html(state, words)} {escape(words)}</li>"
        for state, (_css, _letter, words) in ROW_MARK.items()
    )
    return f'<ol class="ms-legend ms-phase-key">{items}</ol><ul class="ms-legend">{marks}</ul>'


def filtered(golden: list[dict], steps: list[dict]) -> list[dict]:
    columns = streamlit.columns(4)
    chosen_set = columns[0].selectbox("Set", ["All", *SETS.values()])
    evals = sorted({row["eval"] for row in golden})
    chosen_eval = columns[1].selectbox("Eval", ["All", *evals])
    latest = [step for step in steps if step["run"] is not None]
    result = columns[2].selectbox("Result in the latest run", ["Any", "Passed", "Failed", "Not run"])
    words = columns[3].text_input("Search the questions")
    wanted = {"Passed": "pass", "Failed": "fail", "Not run": "not_run"}.get(result)
    rows = []
    for row in golden:
        if chosen_set != "All" and SETS.get(row.get("test_set", "")) != chosen_set:
            continue
        if chosen_eval != "All" and row["eval"] != chosen_eval:
            continue
        if wanted and (row_state(latest[-1], row["test_id"]) if latest else "not_run") != wanted:
            continue
        if words and words.lower() not in (question_text(row) + row.get("expected_behavior", "")).lower():
            continue
        rows.append(row)
    return rows


def phase_record_html(step: dict, test_id: str) -> str:
    record = ((step["run"] or {}).get("rows") or {}).get(test_id)
    if not record:
        return f"<p class='ms-note'><b>{escape(step['name'])}.</b> Not in this phase.</p>"
    verdicts = record.get("checks", {}).items()
    words = {True: "passed", False: "failed", None: "not scored"}
    names = {entry["id"]: entry["eval"] for entry in load_rubric()["evals"]}
    checks = "; ".join(f"{eval_id} {words[ok]} ({names.get(eval_id, '')})" for eval_id, ok in verdicts)
    checks = checks or "no check applies"
    reply = record.get("reply") or {}
    said = f"<blockquote class='ms-reply'>{escape(reply.get('text', ''))}</blockquote>" if reply else ""
    status = ROW_MARK[record["status"]][2]
    return f"<p><b>{escape(step['name'])}: {escape(status)}.</b> {escape(checks)}.</p>{said}"


def show_question(golden: list[dict], steps: list[dict]) -> None:
    """One question in full: what it asks, what should happen, and what the bot did in each phase."""
    visible = [row["test_id"] for row in golden if row.get("user_input")]
    test_id = streamlit.selectbox("Open one question", visible, index=None, placeholder="Pick a question ID")
    if not test_id:
        return
    row = next(item for item in golden if item["test_id"] == test_id)
    parts = [
        f"<h3 class='ms-h3'>{escape(test_id)}: {escape(question_text(row))}</h3>",
        f"<p><b>What should happen.</b> {escape(row.get('expected_behavior', ''))}</p>",
    ]
    parts += [phase_record_html(step, test_id) for step in steps]
    render("".join(parts))


def show_questions(runs: list[dict]) -> None:
    heading = '<h2 class="ms-h2" id="questions">Every question, in every phase</h2>'
    golden = load_golden()
    if not golden:
        render(heading + "<p>The test questions have not been written yet.</p>")
        return
    steps = phases(runs)
    withheld = sum(1 for row in golden if not row.get("user_input"))
    render(
        heading + f"<p>All {len(golden)} questions in the golden set, split into three sets. The table below "
        "shows each set against each phase of testing, then every question with its result in each phase. "
        f"The {withheld} blind test questions are listed, but their text stays hidden until the blind run, "
        "so nobody can tune the bot to them.</p>" + phase_grid_html(golden, steps)
    )
    rows = filtered(golden, steps)
    render(
        f"<p class='ms-tally'>{len(rows)} of {len(golden)} questions shown</p>"
        + phase_key_html(steps)
        + ledger_html(rows, steps)
    )
    show_question(golden, steps)
    streamlit.download_button(
        "Download golden_set.csv", GOLDEN_PATH.read_bytes(), file_name="golden_set.csv", mime="text/csv"
    )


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
    streamlit.set_page_config(
        page_title="Groww support bot mark sheet", layout="wide", initial_sidebar_state="expanded"
    )
    streamlit.html(f"<style>{(ROOT / 'style.css').read_text(encoding='utf-8')}</style>")
    rubric = with_brief_names(load_rubric())
    runs = choose_runs()
    complete = full_runs(runs)
    latest = complete[-1] if complete else None
    outcomes = {entry["id"]: eval_outcome(entry, latest) for entry in rubric["evals"]}
    show_contents()
    show_top(rubric, latest, outcomes, runs)
    show_findings(runs)
    show_rubric(rubric, outcomes)
    show_required_checks(rubric, latest, outcomes)
    show_questions(runs)
    show_history(rubric, runs)
    show_calibration(calibrated_run(runs) or latest)


if __name__ == "__main__":
    main()
