# MAI500 student assistant

A chatbot that answers students' questions about one unit (outline, assessments, policies) **only from
that unit's documents**. Every answer shows the document, page and a word-for-word quote. When the
documents don't say, it replies "I cannot confirm" instead of guessing.

It uses retrieval-augmented generation with a stock model (Qwen3.5-4B), not fine-tuning:

- Retrieval finds the pages that share the most rare words with the question (no vector database;
  one unit's documents are small).
- The model must reply in JSON with quotes. Each quote is checked against the page text; an answer
  with no real quote becomes "I cannot confirm".
- A second pass checks the pages the answer did not cite for a different number on the same thing
  (the MAI500 outline gives two late-penalty rules, on pages 13 and 29). When the documents disagree,
  the reply shows each page's own words side by side instead of the model's summary, because a small
  model tends to merge two rules into one that neither page states.
- PDF pages are read in layout mode, so table rows stay together (" | " between columns) and the
  model can match "Unit Coordinator" to the name below it.
- Wellbeing or safety messages never go to the model; the student is pointed to ASA support services.

## Files

| File | What it is |
|---|---|
| `rag.py` | Chunking, retrieval, prompts, quote check, conflict pass. No Modal code. |
| `app.py` | The Modal app: GPU `Model` class (vLLM) and the CPU `web` endpoint (page + API + password). |
| `static/index.html` | The chat page. |
| `eval.py`, `eval_questions.json` | Evaluation: 49 test questions, with vs without documents. Results go to `evidence/`. |
| `tests/` | Unit tests with a fake model (`uv run pytest`). |
| `knowledge/` | The unit documents. **Git-ignored**: they belong to the institute and are uploaded to Modal instead. |

## Run the tests locally

```powershell
uv sync
uv run pytest
uv run python eval.py --retrieval-only
```

`--retrieval-only` checks that retrieval finds the expected page for every answerable test question,
without using a GPU.

## Deploy to Modal

Needs the Modal CLI signed in (`modal setup`) and the model weights already in the `mai600-qwen`
Volume (downloaded once for MAI600; this app only reads them). Run from this folder:

```powershell
$env:PYTHONUTF8 = "1"
```

1. Choose a class password and store it as a Modal Secret:

   ```powershell
   modal secret create student-assistant-password CLASS_PASSWORD=<choose-a-password>
   ```

2. Upload the unit documents (PDF, TXT or MD):

   ```powershell
   modal volume create student-assistant-docs
   modal volume put student-assistant-docs knowledge/MAI500_v0.1.pdf /
   ```

3. Deploy. This prints the page URL (`https://<workspace>--student-assistant.modal.run`):

   ```powershell
   modal deploy app.py
   ```

4. Before a rehearsal or the demo, wake the model (the first start loads it, about 1-3 minutes):

   ```powershell
   modal run app.py::warm
   ```

To change the documents, `modal volume put` the new files (add `--force` to replace one) and run
`modal deploy app.py` again so the page reads them.

## Evaluate

With the app deployed:

```powershell
uv run python eval.py
```

This runs every question twice: through the full pipeline (with documents) and through the same model
with no documents (the baseline). It saves answers, sources, timings and a summary to
`evidence/eval_results.json`: accuracy, correct citations, hallucination rate, correct refusals,
cold-start and warm response times, and an estimated GPU cost per question. Scoring is automatic, so
read the saved answers too. Use `--skip-baseline` to halve the GPU time, or `--only 30 42` to rerun
some questions.

`evidence/eval_results.json` contains short quotes from the unit documents. Decide whether to commit
it, since this repository is public.

## Costs and limits

- The GPU (L4, about $0.80/hour; A10 about $1.10/hour if no L4 is free) runs only while answering,
  and stops 5 minutes after the last question. Serving the page uses a CPU container only.
- Each web container answers at most 300 questions a day. Keep a workspace spending limit set in the
  Modal dashboard as the real backstop.
- The first question after a quiet period waits for a cold start (1-3 minutes); the page asks the
  student to try again in a minute if it takes longer than 100 seconds.
- Keyword retrieval can miss paraphrases it has no synonym for (see `RELATED` in `rag.py`).
- Quotes from tables are accepted as in-order phrases close together, not one exact string. That lets
  real table rows through, but a quote that pairs a heading with the wrong nearby cell could pass too.
- The 4B model still misreads some tables (for example naming both staff members as lecturers). The
  quote check usually turns those into "I cannot confirm", which is safe but unhelpful.

## Privacy

- The model only sees the question and unit-document excerpts. The app has no accounts and stores no
  questions; nothing is logged by the app itself. Processing happens on Modal (US).
- The page asks students not to type personal or health details, and says clearly that it is an AI.
