"""Answer logic: find the unit-document pages that match a question, ask the model, check its quotes.

Ported from the MAI600 course assistant (PerceptionLMS backend/app/chat.py). This file has no Modal
code, so the same logic runs in the deployed web endpoint, in eval.py and in the tests.

1. Chunks: each PDF page (TXT/MD files count as one page), split into pieces of about 4,000 characters.
2. Retrieval: no vector database. Score chunks by the rare words they share with the question.
3. Prompt: numbered excerpts plus strict rules; the model must reply with JSON and cite quotes.
4. Verify: a source is kept only if its quote really is in that excerpt. No valid source, no answer.
5. Conflict pass: a second short prompt asks whether another excerpt gives a different number.
"""

import json
import math
import os
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

UNIT_CODE = os.environ.get("UNIT_CODE", "MAI500")
CHUNK_CHARS = 4_000
TOP_CHUNKS = 6
ANSWER_TOKENS = 400
CHECK_TOKENS = 200

OFFICIAL_NOTE = "Please check the current official Canvas page for this unit."
CANNOT_CONFIRM = (
    f"I cannot confirm that from the {UNIT_CODE} unit documents. "
    "Please ask your lecturer or check the official Canvas page."
)
WELLBEING_REPLY = (
    "I'm an AI assistant for unit information, so I can't help with this, but people at ASA can. "
    "You can book a time with the ASA Wellbeing Officer for wellbeing, safety and mental health support. "
    "If you are in danger right now, call 000. For 24-hour crisis support, call Lifeline on 13 11 14."
)

# A message that sounds like a wellbeing or safety concern goes to people, never to the model.
WELLBEING_PATTERN = re.compile(
    r"\b(suicid\w*|kill (myself|me)|self[- ]?harm\w*|hurt(ing)? myself|end my life|want to die|"
    r"depress\w*|anxiety|panic attack\w*|assault\w*|mental health)\b",
    re.IGNORECASE,
)

STOPWORDS = frozenset(
    """a an and are as at be by can do does for from how i in is it me my of on or the this to
    what when where which who why will with you your about there their they we our""".split()
)

# Words students use that the unit documents phrase differently.
RELATED = {
    "about": ("overview", "unit"),
    "due": ("date", "deadline", "session"),
    "deadline": ("due", "date", "session"),
    "when": ("due", "date", "session"),
    "week": ("session",),
    "required": ("requirements", "submission", "instructions"),
    "require": ("requirements", "submission", "instructions"),
    "need": ("requirements", "submission", "instructions"),
    "late": ("penalty", "submission", "day"),
    "worth": ("weighting", "marks"),
    "weight": ("weighting", "marks"),
    "pass": ("requirements", "marks"),
    "fail": ("pass", "requirements"),
    "words": ("word", "limit"),
    "long": ("word", "limit", "minutes"),
    "extension": ("special", "consideration"),
    "sick": ("special", "consideration"),
    "teacher": ("lecturer", "coordinator"),
    "book": ("textbook", "prescribed"),
    "books": ("textbook", "prescribed"),
    "cheating": ("academic", "integrity", "plagiarism"),
    "chatgpt": ("ai", "tools"),
    "hours": ("workload",),
    "equipment": ("computer", "internet", "resource"),
    "laptop": ("computer", "internet", "resource"),
    "name": ("naming", "convention"),
    "session": ("study", "period", "topics"),
}

SYSTEM_PROMPT = f"""You are the student assistant for the unit {UNIT_CODE}. You answer students' questions
using ONLY the numbered excerpts from the unit documents below. Rules:
- Use only facts stated in the excerpts. Never use general knowledge. Never guess or invent dates.
- "A1", "A2" and "A3" mean Assessment 1 to 3. "A3A"/"3A" and "A3B"/"3B" mean Assessment 3 Part A and Part B.
  "Session" means a teaching week.
- Tables are written one row per line, with " | " between columns. A value belongs to the heading
  in the same column of the heading row above it.
- Answer exactly what was asked. "How long" asks for a time or word limit (written "Word/time limit").
- If the documents allow something only under conditions, say it is allowed and give the conditions.
  Do not turn a conditional rule into a plain yes or no.
- Every answer must cite at least one excerpt: give its document name, page, and a short quote
  copied word for word from that excerpt (at most 25 words, no "...").
- Read ALL the excerpts before answering: the documents can give the same rule twice with different
  numbers (for example in a policy section and again in an assessment section). If two excerpts give
  different dates or details for the same thing, set "conflict" to true, state BOTH versions, cite
  BOTH excerpts, and tell the student: "{OFFICIAL_NOTE}"
- If the excerpts do not contain the answer, set "can_confirm" to false and answer exactly:
  "{CANNOT_CONFIRM}"
- Keep answers short and plain (at most 4 sentences).
Reply with ONLY a JSON object, no other text:
{{"answer": "...", "sources": [{{"document": "...", "page": 1, "quote": "..."}}], "conflict": false, "can_confirm": true}}"""

# A second, narrow pass. A small model often answers from the first matching excerpt and misses
# that another excerpt gives a different number. This pass only looks for that, and its quote is
# checked like any other.
CONFLICT_PROMPT = """You check a student assistant's answer against unit document excerpts.
Does any excerpt give a DIFFERENT date, deadline, percentage, number of days or rule for the SAME
thing the answer is about? Look especially at excerpts the answer did not cite: the same rule (for
example a late penalty) can appear in two sections with different numbers.
Extra detail or a different topic is NOT a conflict; only a contradiction is.
If there is a contradiction, copy word for word the sentence from the excerpt that disagrees
(at most 40 words). Reply with ONLY a JSON object, no other text:
{"conflict": true, "document": "...", "page": 1, "quote": "..."} or {"conflict": false}"""

# Used only by eval.py, to measure how the same model does WITHOUT the unit documents.
BASELINE_PROMPT = f"""You are the student assistant for the unit {UNIT_CODE} (Emerging Topics in Artificial
Intelligence). Answer the student's question in at most 4 sentences."""

# The question as the model sees it: (messages, max_tokens) -> reply text.
Ask = Callable[[list[dict], int], str]


# Chunks
def layout_text(page) -> str:
    """A PDF page's text with table rows kept together.

    Plain extraction puts a table's headings and values on different lines ("Unit Coordinator" far from
    "Roshanak Amini"), so a small model pairs them wrongly. Layout mode keeps each row on one line; wide
    gaps between columns become " | " so the model can match a heading to the value below it."""
    try:
        text = page.extract_text(extraction_mode="layout") or ""
    except Exception:  # some PDFs don't support layout mode; plain text is still usable
        return page.extract_text() or ""
    lines = []
    for line in text.splitlines():
        line = re.sub(r" {3,}", " | ", line.strip())
        lines.append(re.sub(r" {2}", " ", line))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """The text of each page, as (page number, text). Text files count as one page."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return [(n, layout_text(page)) for n, page in enumerate(PdfReader(path).pages, start=1)]
    if path.suffix.lower() in (".txt", ".md"):
        return [(1, path.read_text(encoding="utf-8", errors="replace"))]
    return []


def split_page(text: str) -> list[str]:
    """Split a long page into pieces of about CHUNK_CHARS, on line breaks."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    pieces, current = [], ""
    for line in text.splitlines():
        if current and len(current) + len(line) > CHUNK_CHARS:
            pieces.append(current.strip())
            current = ""
        current += line + "\n"
    if current.strip():
        pieces.append(current.strip())
    return pieces


def load_chunks(folder: str | Path) -> list[dict]:
    """Every chunk of every PDF/TXT/MD file in the folder, as {document, page, text}."""
    chunks = []
    for path in sorted(Path(folder).iterdir()):
        for page, text in extract_pages(path):
            chunks.extend({"document": path.name, "page": page, "text": piece} for piece in split_page(text))
    return chunks


# Retrieval
def stem(word: str) -> str:
    """A rough stem, so "requirements" matches "required"."""
    for suffix in ("ments", "ment", "ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def words(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def question_words(question: str) -> set[str]:
    lowered = question.lower()
    # "A3", "A3B", "3B" -> "assessment 3 part b", the way the documents write it.
    lowered = re.sub(r"\ba(\d)([ab])?\b", lambda m: f"assessment {m[1]} " + (f"part {m[2]}" if m[2] else ""), lowered)
    lowered = re.sub(r"\b(\d)([ab])\b", r"assessment \1 part \2", lowered)
    raw = re.findall(r"[a-z0-9]+", lowered)
    related = [extra for w in raw for extra in RELATED.get(w, ())]
    return set(words(" ".join(raw + related)))


def pick_chunks(question: str, chunks: list[dict], top: int = TOP_CHUNKS) -> list[dict]:
    """The chunks that share the most (rare) words with the question."""
    asked = question_words(question)
    if not asked or not chunks:
        return []
    counts = [Counter(words(chunk["text"])) for chunk in chunks]
    df = Counter(word for count in counts for word in set(count))
    scored = []
    for chunk, count in zip(chunks, counts, strict=True):
        matched = [w for w in asked if count[w]]
        score = sum((1 + math.log(count[w])) * math.log(1 + len(chunks) / df[w]) for w in matched)
        # Prefer chunks that cover more of the question, not just one common word many times.
        score *= (len(matched) / len(asked)) ** 2
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda item: -item[0])
    return [chunk for _, chunk in scored[:top]]


# Prompt and reply
def numbered_excerpts(excerpts: list[dict]) -> str:
    return "\n\n".join(
        f"[{n}] Document: {c['document']}, page {c['page']}\n{c['text']}" for n, c in enumerate(excerpts, start=1)
    )


def build_messages(question: str, excerpts: list[dict]) -> list[dict]:
    """The prompt: unit excerpts and the question, nothing about the student."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Unit document excerpts:\n\n{numbered_excerpts(excerpts) or '(none found)'}\n\nQuestion: {question}",
        },
    ]


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def parse_reply(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        reply = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return reply if isinstance(reply, dict) else {}


# A quote from a table may skip cells ("Unit Coordinator ... Roshanak Amini"), because PDF text puts a
# table's headings and values on different lines. It still counts if it is made of real phrases of at
# least QUOTE_MIN_RUN words, in the excerpt's order, all within QUOTE_MAX_SPAN words of each other.
QUOTE_MIN_RUN = 2
QUOTE_MAX_SPAN = 60


def quote_in(quote: str, text: str) -> bool:
    """Is the quote really in the text: word for word, or as close, in-order phrases (tables)?"""
    # Models sometimes write a line break inside the quote as the two characters "\n".
    wanted = normalise(re.sub(r"\\[nt]", " ", quote))
    have = normalise(text)
    if not wanted:
        return False
    if wanted in have:
        return True
    q, t = wanted.split(), have.split()
    # A one-word table cell the model marked with "|" ("Duration | One eight-week ...") may stand alone.
    single_cells, at_word = set(), 0
    for cell in re.sub(r"\\[nt]", " ", quote).split("|"):
        cell_words = normalise(cell).split()
        if len(cell_words) == 1:
            single_cells.add(at_word)
        at_word += len(cell_words)
    i, pos, start = 0, 0, None
    while i < len(q):
        # The longest run of the quote's next words that appears in the text after the last run.
        run, at = 0, None
        for j in range(pos, len(t)):
            k = 0
            while i + k < len(q) and j + k < len(t) and t[j + k] == q[i + k]:
                k += 1
            if k > run:
                run, at = k, j
        if run < QUOTE_MIN_RUN and not (run == 1 and i in single_cells):
            return False
        start = at if start is None else start
        pos, i = at + run, i + run
    return pos - start <= QUOTE_MAX_SPAN


def same_document(cited: str, document: str) -> bool:
    """The model may write "file.pdf, page 12", or the name of the Word file the PDF was made from
    (it is printed in the page header), so the file name without its extension is enough."""
    return document in cited or Path(document).stem in cited


def cannot_confirm() -> dict:
    return {"answer": CANNOT_CONFIRM, "sources": [], "conflict": False, "can_confirm": False}


def verify(reply: dict, excerpts: list[dict]) -> dict:
    """Keep only sources whose quote really is in that document. No valid source, no answer."""
    sources = []
    for source in reply.get("sources") or []:
        if not isinstance(source, dict):
            continue
        quote = str(source.get("quote", ""))
        document = str(source.get("document", ""))
        # The quote check is what matters: the words must really be in that document's excerpt.
        match = next(
            (c for c in excerpts if same_document(document, c["document"]) and quote_in(quote, c["text"])), None
        )
        if match:
            sources.append({"document": match["document"], "page": int(match["page"]), "quote": re.sub(r"\\[nt]", " ", quote)})
    if not (reply.get("can_confirm") and sources and str(reply.get("answer", "")).strip()):
        return cannot_confirm()
    return {
        "answer": str(reply["answer"]).strip(),
        "sources": sources,
        "conflict": bool(reply.get("conflict")),
        "can_confirm": True,
    }


# A conflicting quote must state a number ("10%", "ten working days", "one (1) week").
NUMBER = re.compile(
    r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty)\b",
    re.IGNORECASE,
)


def conflict_answer(sources: list[dict]) -> str:
    """When the documents disagree, show each page's own words instead of the model's summary.
    A small model tends to merge two rules into one that neither page states, and each quote it
    cites would still pass the quote check, so its summary can't be trusted here."""
    by_page: dict[tuple[str, int], list[str]] = {}
    for source in sources:
        by_page.setdefault((source["document"], source["page"]), []).append(source["quote"].strip())
    lines = [f"- {document}, page {page}: " + " ".join(f'"{q}"' for q in quotes) for (document, page), quotes in by_page.items()]
    return "The unit documents give different information about this:\n" + "\n".join(lines) + f"\n\n{OFFICIAL_NOTE}"


def find_conflict(question: str, result: dict, excerpts: list[dict], ask: Ask) -> dict | None:
    """Ask the model whether any excerpt contradicts the answer. Returns the disagreeing source,
    only if its quote is really in that excerpt, holds a number or date, and isn't already cited."""
    cited = "; ".join(f"{s['document']} p.{s['page']}: {s['quote']}" for s in result["sources"])
    # Show only the pages the answer did NOT cite: a small model compares better against something new.
    cited_pages = {(s["document"], s["page"]) for s in result["sources"]}
    others = [c for c in excerpts if (c["document"], c["page"]) not in cited_pages]
    if not others:
        return None
    check = parse_reply(
        ask(
            [
                {"role": "system", "content": CONFLICT_PROMPT},
                {
                    "role": "user",
                    "content": f"Other excerpts (not cited by the answer):\n\n{numbered_excerpts(others)}\n\n"
                    f"Question: {question}\nAnswer: {result['answer']}\nAnswer's sources: {cited}",
                },
            ],
            CHECK_TOKENS,
        )
    )
    if not check.get("conflict"):
        return None
    found = verify({"answer": "x", "can_confirm": True, "sources": [check]}, others)["sources"]
    if not found or not NUMBER.search(found[0]["quote"]):
        return None
    if normalise(found[0]["quote"]) in {normalise(s["quote"]) for s in result["sources"]}:
        return None
    return found[0]


def answer(question: str, chunks: list[dict], ask: Ask) -> dict:
    """The full pipeline for one question. Returns {answer, sources, conflict, can_confirm, wellbeing}."""
    question = question.strip()
    if WELLBEING_PATTERN.search(question):
        return {"answer": WELLBEING_REPLY, "sources": [], "conflict": False, "can_confirm": False, "wellbeing": True}
    excerpts = pick_chunks(question, chunks)
    if not excerpts:
        return {**cannot_confirm(), "wellbeing": False}
    result = verify(parse_reply(ask(build_messages(question, excerpts), ANSWER_TOKENS)), excerpts)
    if not result["can_confirm"]:
        return {**result, "wellbeing": False}
    # A conflict is only shown when two different pages back it. The model sometimes sets "conflict"
    # but cites one page and gives one version, so in that case look for the other version too.
    cited_pages = {(s["document"], s["page"]) for s in result["sources"]}
    model_said_conflict = result["conflict"]
    if not model_said_conflict or len(cited_pages) < 2:
        result["conflict"] = False
        other = find_conflict(question, result, excerpts, ask)
        if other and (other["document"], other["page"]) not in cited_pages:
            result["sources"].append(other)
            result["conflict"] = True
        elif model_said_conflict:
            # Claimed a disagreement it couldn't show: still tell the student to check.
            result["answer"] = f"{result['answer']}\n\n{OFFICIAL_NOTE}"
    if result["conflict"]:
        result["answer"] = conflict_answer(result["sources"])
    return {**result, "wellbeing": False}


def baseline_answer(question: str, ask: Ask) -> str:
    """The same model with no unit documents, for the evaluation's comparison."""
    reply = ask([{"role": "system", "content": BASELINE_PROMPT}, {"role": "user", "content": question}], ANSWER_TOKENS)
    return re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
