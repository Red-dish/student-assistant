"""Tests for rag.py with a fake model, so they run without Modal or a GPU."""

import json
from pathlib import Path

import pytest

import rag

CHUNKS = [
    {"document": "outline.pdf", "page": 9, "text": "A3 Part A: Emerging AI Group Project. Due date Session 8. Weighting 20%."},
    {"document": "outline.pdf", "page": 29, "text": "Late submission will be reduced by 5% per day of the total marks."},
    {"document": "outline.pdf", "page": 13, "text": "Late work is penalised 10% per day."},
]


def fake_model(*replies: dict):
    """A model that returns the given JSON replies in order, and records the prompts it saw."""
    queue = [json.dumps(r) for r in replies]
    seen: list[list[dict]] = []

    def ask(messages: list[dict], max_tokens: int) -> str:
        seen.append(messages)
        return queue.pop(0) if queue else json.dumps({"conflict": False})

    ask.seen = seen
    return ask


def test_a3_is_read_as_assessment_3():
    assert set(rag.words("assessment 3 part b")) <= rag.question_words("when is a3b due")
    assert set(rag.words("assessment 3")) <= rag.question_words("wen is A3 due??")


def test_retrieval_puts_the_matching_page_first():
    assert rag.pick_chunks("When is A3 due?", CHUNKS)[0]["page"] == 9


def test_verified_answer_keeps_its_source():
    ask = fake_model({
        "answer": "Assessment 3 Part A is due in Session 8.",
        "sources": [{"document": "outline.pdf", "page": 9, "quote": "Due date Session 8."}],
        "conflict": False,
        "can_confirm": True,
    })
    result = rag.answer("When is A3 due?", CHUNKS, ask)
    assert result["can_confirm"] and result["sources"][0]["page"] == 9
    assert "Session 8" in result["answer"]


def test_invented_quote_becomes_cannot_confirm():
    ask = fake_model({
        "answer": "A3 is due on 14 March.",
        "sources": [{"document": "outline.pdf", "page": 9, "quote": "Due on 14 March"}],
        "conflict": False,
        "can_confirm": True,
    })
    result = rag.answer("When is A3 due?", CHUNKS, ask)
    assert not result["can_confirm"]
    assert result["answer"] == rag.CANNOT_CONFIRM


def test_unparseable_reply_becomes_cannot_confirm():
    def ask(messages, max_tokens):
        return "Sure! A3 is due soon."

    assert rag.answer("When is A3 due?", CHUNKS, ask)["answer"] == rag.CANNOT_CONFIRM


def test_conflict_pass_adds_the_disagreeing_source():
    ask = fake_model(
        {
            "answer": "Late work loses 5% per day.",
            "sources": [{"document": "outline.pdf", "page": 29, "quote": "reduced by 5% per day"}],
            "conflict": False,
            "can_confirm": True,
        },
        {"conflict": True, "document": "outline.pdf", "page": 13, "quote": "Late work is penalised 10% per day."},
    )
    result = rag.answer("What is the late penalty?", CHUNKS, ask)
    assert result["conflict"]
    assert [s["page"] for s in result["sources"]] == [29, 13]
    assert rag.OFFICIAL_NOTE in result["answer"]


def test_conflict_without_a_number_is_ignored():
    ask = fake_model(
        {
            "answer": "Late work loses 5% per day.",
            "sources": [{"document": "outline.pdf", "page": 29, "quote": "reduced by 5% per day"}],
            "conflict": False,
            "can_confirm": True,
        },
        {"conflict": True, "document": "outline.pdf", "page": 13, "quote": "Late work is penalised"},
    )
    assert not rag.answer("What is the late penalty?", CHUNKS, ask)["conflict"]


def test_claimed_conflict_on_one_page_fetches_the_other_version():
    ask = fake_model(
        {
            "answer": "Late work loses 10% per day.",
            "sources": [{"document": "outline.pdf", "page": 13, "quote": "penalised 10% per day"}],
            "conflict": True,
            "can_confirm": True,
        },
        {"conflict": True, "document": "outline.pdf", "page": 29, "quote": "reduced by 5% per day"},
    )
    result = rag.answer("What is the late penalty?", CHUNKS, ask)
    assert result["conflict"] and [s["page"] for s in result["sources"]] == [13, 29]
    assert len(ask.seen) == 2


def test_claimed_conflict_that_cannot_be_shown_is_dropped_but_warns():
    ask = fake_model(
        {
            "answer": "Late work loses 10% per day.",
            "sources": [{"document": "outline.pdf", "page": 13, "quote": "penalised 10% per day"}],
            "conflict": True,
            "can_confirm": True,
        },
        {"conflict": False},
    )
    result = rag.answer("What is the late penalty?", CHUNKS, ask)
    assert not result["conflict"]
    assert result["answer"].endswith(rag.OFFICIAL_NOTE)


TABLE = "Associated HE | Duration | Unit Coordinator | Unit Lecturer/tutor\nMaster of | One eight-week | Roshanak Amini | Rekha Nachiappan"


@pytest.mark.parametrize(
    "quote",
    [
        "Unit Coordinator Roshanak Amini",  # a table row read across lines and cells
        "Unit Coordinator | Unit Lecturer/tutor\\nMaster of",  # a literal \n written by the model
    ],
)
def test_table_quotes_are_accepted(quote):
    assert rag.quote_in(quote, TABLE)


@pytest.mark.parametrize("quote", ["Unit Coordinator Jane Smith", "the unit coordinator is Roshanak"])
def test_made_up_table_quotes_are_rejected(quote):
    assert not rag.quote_in(quote, TABLE)


def test_word_file_name_counts_as_the_pdf():
    assert rag.same_document("MAI500_v0.1.docx", "MAI500_v0.1.pdf")
    assert not rag.same_document("other.pdf", "MAI500_v0.1.pdf")


def test_layout_text_marks_table_columns():
    class Page:
        def extract_text(self, extraction_mode="plain"):
            return "  Unit Coordinator        Unit Lecturer\n  Roshanak  Amini          Rekha Nachiappan\n\n\n\nNext"

    assert rag.layout_text(Page()) == "Unit Coordinator | Unit Lecturer\nRoshanak Amini | Rekha Nachiappan\n\nNext"


@pytest.mark.parametrize("question", ["I feel depressed about this unit", "I want to hurt myself"])
def test_wellbeing_questions_never_reach_the_model(question):
    ask = fake_model()
    result = rag.answer(question, CHUNKS, ask)
    assert result["wellbeing"] and ask.seen == []
    assert "Wellbeing Officer" in result["answer"]


def test_no_matching_pages_skips_the_model():
    ask = fake_model()
    assert rag.answer("zzzz qqqq", CHUNKS, ask)["answer"] == rag.CANNOT_CONFIRM
    assert ask.seen == []


def test_prompt_contains_only_excerpts_and_question():
    messages = rag.build_messages("When is A3 due?", CHUNKS[:1])
    assert "[1] Document: outline.pdf, page 9" in messages[1]["content"]
    assert messages[1]["content"].endswith("Question: When is A3 due?")


KNOWLEDGE = Path(__file__).resolve().parents[1] / "knowledge"


@pytest.mark.skipif(not any(KNOWLEDGE.glob("*.pdf")), reason="unit documents not on this computer")
def test_real_documents_load_with_page_numbers():
    chunks = rag.load_chunks(KNOWLEDGE)
    assert chunks and all(c["page"] >= 1 and c["text"] for c in chunks)
    assert rag.pick_chunks("What is the late submission penalty?", chunks)[0]["page"] in {13, 29}


def test_one_word_table_cell_is_accepted_only_when_marked():
    text = "Associated HE | Duration | Level\nMaster of | One eight-week | First year\nInformation | study period (8 | (500"
    assert rag.quote_in("Duration | One eight-week study period (8", text)
    assert not rag.quote_in("Duration One eight-week study period (8 weeks", text)


def test_conflict_check_only_sees_uncited_pages():
    ask = fake_model(
        {
            "answer": "Late work loses 5% per day.",
            "sources": [{"document": "outline.pdf", "page": 29, "quote": "reduced by 5% per day"}],
            "conflict": False,
            "can_confirm": True,
        },
        {"conflict": False},
    )
    rag.answer("What is the late penalty?", CHUNKS, ask)
    check_prompt = ask.seen[1][1]["content"]
    assert "page 13" in check_prompt and "page 29" not in check_prompt.split("Question:")[0]


def test_conflict_answer_shows_the_quotes_not_the_models_summary():
    ask = fake_model({
        "answer": "5% for the first week, then 10% after that.",  # a merged rule neither page states
        "sources": [
            {"document": "outline.pdf", "page": 29, "quote": "reduced by 5% per day"},
            {"document": "outline.pdf", "page": 13, "quote": "penalised 10% per day"},
        ],
        "conflict": True,
        "can_confirm": True,
    })
    result = rag.answer("What is the late penalty?", CHUNKS, ask)
    assert result["conflict"] and "first week" not in result["answer"]
    assert '"reduced by 5% per day"' in result["answer"] and '"penalised 10% per day"' in result["answer"]


def test_number_words_count_as_numbers_in_a_conflict():
    chunks = CHUNKS + [{"document": "outline.pdf", "page": 14, "text": "Work more than ten working days late is awarded zero marks."}]
    ask = fake_model(
        {
            "answer": "Late work is not accepted after one week.",
            "sources": [{"document": "outline.pdf", "page": 29, "quote": "reduced by 5% per day"}],
            "conflict": False,
            "can_confirm": True,
        },
        {"conflict": True, "document": "outline.pdf", "page": 14, "quote": "more than ten working days late is awarded zero marks"},
    )
    assert rag.answer("Is late work accepted?", chunks, ask)["conflict"]
