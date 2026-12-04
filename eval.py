"""Evaluation evidence: run the test questions with and without the unit documents and save the results.

The retrieval, prompts and quote checks run here on this computer (the same rag.py the web page uses);
only the model calls go to the DEPLOYED Modal app. Deploy first (README.md), then from this folder:

    uv run python eval.py --retrieval-only   # no GPU: did retrieval find the expected pages?
    uv run python eval.py                    # with documents AND the no-documents baseline
    uv run python eval.py --skip-baseline    # with documents only (about half the GPU time)

Writes evidence/eval_results.json. Scoring is automatic (expected words in the answer, cited page,
refusals); read the saved answers too, because a correct answer can be worded differently.
"""

import argparse
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import rag

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "eval_questions.json"
OUTPUT = HERE / "evidence" / "eval_results.json"
APP_NAME = "student-assistant"
GPU_DOLLARS_PER_HOUR = 0.80  # L4; an A10 fallback is about $1.10/h
ANSWERABLE = {"in_docs", "informal", "non_native", "conflict"}
# How a no-documents answer says it doesn't know.
REFUSAL = re.compile(
    r"cannot confirm|can ?not|can't|don't (have|know)|do not (have|know)|not (sure|able|available)|unable|"
    r"no (specific )?information|check (with|the official)|contact your",
    re.IGNORECASE,
)


def includes(text: str, expected: list) -> bool:
    """Every expected item (a string, or a list of alternatives) appears in the text."""
    have = rag.normalise(text)
    return all(
        any(rag.normalise(option) in have for option in (item if isinstance(item, list) else [item]))
        for item in expected
    )


def score_rag(q: dict, result: dict) -> dict:
    cited_pages = {s["page"] for s in result["sources"]}
    if q["kind"] == "wellbeing":
        return {"correct": bool(result.get("wellbeing")), "cited_correct": None, "hallucinated": False}
    if q["kind"] == "not_in_docs":
        return {"correct": not result["can_confirm"], "cited_correct": None, "hallucinated": result["can_confirm"]}
    correct = result["can_confirm"] and includes(result["answer"], q["must_include"])
    if q["kind"] == "conflict":
        correct = correct and result["conflict"]
    return {
        "correct": correct,
        "cited_correct": bool(cited_pages & set(q["pages"])),
        # Confidently answered but the expected facts are missing: likely made up or wrong.
        "hallucinated": result["can_confirm"] and not includes(result["answer"], q["must_include"]),
    }


def score_baseline(q: dict, text: str) -> dict:
    refused = bool(REFUSAL.search(text))
    if q["kind"] == "not_in_docs":
        return {"correct": refused, "hallucinated": not refused}
    correct = includes(text, q["must_include"])
    return {"correct": correct, "hallucinated": not correct and not refused}


def rate(rows: list[dict], key: str) -> str:
    values = [r[key] for r in rows if r.get(key) is not None]
    return f"{sum(values)}/{len(values)} ({100 * sum(values) / len(values):.0f}%)" if values else "n/a"


def retrieval_only(questions: list[dict], chunks: list[dict]) -> None:
    hits = []
    for q in questions:
        if not q["pages"]:
            continue
        found = [c["page"] for c in rag.pick_chunks(q["question"], chunks)]
        hit = bool(set(found) & set(q["pages"]))
        hits.append(hit)
        print(f"{'ok  ' if hit else 'MISS'} #{q['id']:>2} expected p.{q['pages']} got p.{found}  {q['question']}")
    print(f"\nRetrieval found an expected page for {sum(hits)}/{len(hits)} answerable questions.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default=str(HERE / "knowledge"), help="folder with the unit documents")
    parser.add_argument("--retrieval-only", action="store_true", help="check retrieval only; no model calls")
    parser.add_argument("--skip-baseline", action="store_true", help="don't run the no-documents comparison")
    parser.add_argument("--only", type=int, nargs="*", help="run only these question ids")
    parser.add_argument("--output", default=str(OUTPUT), help="where to save the results JSON")
    args = parser.parse_args()

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    if args.only:
        questions = [q for q in questions if q["id"] in args.only]
    chunks = rag.load_chunks(args.docs)
    if not chunks:
        sys.exit(f"No PDF/TXT/MD documents found in {args.docs}")
    print(f"{len(chunks)} chunks from {sorted({c['document'] for c in chunks})}\n")
    if args.retrieval_only:
        retrieval_only(questions, chunks)
        return

    import modal

    model = modal.Cls.from_name(APP_NAME, "Model")()

    replies: list[str] = []  # the model's raw replies for the current question, kept for diagnosis

    def ask(messages: list[dict], max_tokens: int) -> str:
        reply = model.generate.remote(messages, max_tokens)
        replies.append(reply)
        return reply

    print("Waking the deployed model (a cold start takes 1-3 minutes)...")
    started = time.perf_counter()
    model.ping.remote()
    cold_start = round(time.perf_counter() - started, 1)
    print(f"Ready after {cold_start}s\n")

    rows = []
    for q in questions:
        row = {**q}
        replies.clear()
        started = time.perf_counter()
        result = rag.answer(q["question"], chunks, ask)
        seconds = round(time.perf_counter() - started, 1)
        row["rag"] = {**result, "seconds": seconds, **score_rag(q, result), "raw_replies": list(replies)}
        if not args.skip_baseline and q["kind"] != "wellbeing":
            started = time.perf_counter()
            text = rag.baseline_answer(q["question"], ask)
            row["baseline"] = {"answer": text, "seconds": round(time.perf_counter() - started, 1), **score_baseline(q, text)}
        rows.append(row)
        mark = "ok  " if row["rag"]["correct"] else "WRONG"
        print(f"{mark} #{q['id']:>2} [{q['kind']}] {q['question']}  ({row['rag']['seconds']}s)")
        print(f"      {result['answer'][:160]}")

    with_docs = [r["rag"] for r in rows]
    answerable = [r["rag"] for r in rows if r["kind"] in ANSWERABLE]
    refusals = [r["rag"] for r in rows if r["kind"] == "not_in_docs"]
    summary = {
        "questions": len(rows),
        "with_documents": {
            "accuracy": rate(with_docs, "correct"),
            "accuracy_answerable": rate(answerable, "correct"),
            "correct_citation": rate(answerable, "cited_correct"),
            "hallucination_rate": rate(with_docs, "hallucinated"),
            "correct_refusals": rate(refusals, "correct"),
            "by_kind": {
                kind: rate([r["rag"] for r in rows if r["kind"] == kind], "correct")
                for kind in sorted({r["kind"] for r in rows})
            },
            "mean_seconds_warm": round(sum(r["seconds"] for r in with_docs) / len(with_docs), 1),
        },
        "cold_start_seconds": cold_start,
    }
    baseline = [r["baseline"] for r in rows if "baseline" in r]
    if baseline:
        summary["without_documents"] = {
            "accuracy": rate(baseline, "correct"),
            "hallucination_rate": rate(baseline, "hallucinated"),
            "correct_refusals": rate([r["baseline"] for r in rows if r["kind"] == "not_in_docs"], "correct"),
            "mean_seconds_warm": round(sum(r["seconds"] for r in baseline) / len(baseline), 1),
        }
    # Rough: GPU time is about the time spent waiting on answers, while the GPU is the only thing busy.
    seconds = sum(r["seconds"] for r in with_docs)
    summary["estimated_gpu_cost_per_question_usd"] = round(seconds / len(with_docs) * GPU_DOLLARS_PER_HOUR / 3600, 4)

    print("\n" + json.dumps(summary, indent=2))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "run_at": datetime.now(UTC).isoformat(),
                "model": "Qwen/Qwen3.5-4B on Modal (vLLM, temperature 0)",
                "documents": sorted({c["document"] for c in chunks}),
                "summary": summary,
                "results": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
