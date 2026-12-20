# Eval rubric and results: Groww support bot

A public, read-only page showing how the Groww support and product pulse app is evaluated and how it scored.

The app itself lives in the main project repo: https://github.com/Bhavya-Chadha-256/Multi-Agentic-RAG-Bot-for-Groww

## What the page shows

1. The latest run: when it finished, the golden set version, prompt versions and models.
2. The rubric: 25 evals, each with its grader, pass rule, target, latest score and a pass or fail mark.
3. The three required checks: feasibility, correctness of edits, and grounding and compliance.
4. Judge calibration: how often the LLM judge agrees with human labels.
5. Run history, with each run compared to the one before it.
6. The golden set: a download and a 10-row preview.

Before any run, every eval shows "not run yet". A run is labelled live or rehearsal. In a rehearsal run Claude stood in for the app's models, so its scores are not the app's scores.

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit page. No password, no secrets, no model or network calls, no writes |
| `style.css`, `.streamlit/config.toml` | The page's look: type, colour and layout |
| `rubric.yaml` | The 25 evals, generated from `Evaluation.md` in the main repo. Do not edit by hand |
| `results/` | One JSON file per judged run. A published run is never overwritten |
| `golden_set.csv` | A copy of the main repo's golden set. Planted personal-data values are masked, and blind test rows are withheld until the blind run is done |
| `fixtures/` | Made-up sample runs, used only to preview the layout. The page shows them only when the "Show sample data" switch is on |

Everything except `app.py`, the style files, `fixtures/` and this README is written by `scripts/publish_eval_results.py` in the main repo, which also checks each file for personal data and secrets before it pushes.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.12.
