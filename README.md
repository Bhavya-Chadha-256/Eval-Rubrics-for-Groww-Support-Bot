# Eval rubric and results: Groww support bot

A public, read-only page showing how the Groww support and product pulse app is evaluated and how it scored.

The app itself lives in the main project repo: https://github.com/Bhavya-Chadha-256/Multi-Agentic-RAG-Bot-for-Groww

## What the page shows

A case study in nine steps, dark theme, with a progress rail on the left:

1. The headline: the real AI score on day 1, the practice score, facts traced, personal data found and how far the grader agrees with a person.
2. "What we did": the nine steps, each marked done, in progress or next, and a glossary of the words the page uses.
3. One chapter per step: the 25 checks and how each is graded; the 360 test questions, with a lookup and a table of every question in every run; the practice runs and what each found; the flaw the owner found; the grader check; day 1 on the real AI; the 15 facts traced by hand; the full 180-question run; the hidden questions.
4. Final results: the 25 checks scored on the real AI or in practice, and the course's three required checks.
5. Behind the scenes: every run, the failed questions, the personal-data sweep and every write-up.

A run is labelled real AI or practice. In a practice run Claude stood in for the app's models, so its scores are not the app's scores.

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit page. No password, no secrets, no model or network calls, no writes |
| `style.css`, `.streamlit/config.toml` | The page's look: type, colour and layout |
| `rubric.yaml` | The 25 evals, generated from `Evaluation.md` in the main repo. Do not edit by hand |
| `results/` | One JSON file per judged run. A published run is never overwritten |
| `golden_set.csv` | A copy of the main repo's golden set. Planted personal-data values are masked, and blind test rows are withheld until the blind run is done |
| `fixtures/` | Made-up sample runs, kept for previewing the layout offline. The page never shows them |

Everything except `app.py`, the style files, `fixtures/` and this README is written by `scripts/publish_eval_results.py` in the main repo, which also checks each file for personal data and secrets before it pushes.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Python 3.12, Streamlit 1.50 or later.
