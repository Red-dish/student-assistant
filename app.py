"""MAI500 student assistant on Modal: a chat page that answers only from the unit documents.

Two parts, in one Modal app named "student-assistant" (separate from the MAI600 "mai600-assistant"):
- Model (GPU): stock Qwen/Qwen3.5-4B on vLLM, loaded from the existing "mai600-qwen" Volume.
  Scales to zero SCALEDOWN_SECONDS after the last question.
- web (CPU): serves the chat page, checks the class password, picks the matching document pages,
  calls the Model and checks every quote (rag.py). Serving the page never starts a GPU.

Setup and deploy steps are in README.md. Short version (PowerShell, from this folder):
    $env:PYTHONUTF8 = "1"
    modal secret create student-assistant-password CLASS_PASSWORD=<choose one>
    modal volume create student-assistant-docs
    modal volume put student-assistant-docs knowledge/MAI500_v0.1.pdf /
    modal deploy app.py
    modal run app.py::warm        # before a rehearsal or the demo
"""

import hmac
import os
import time
from datetime import UTC, datetime

import modal

APP_NAME = "student-assistant"
MODEL_ID = "Qwen/Qwen3.5-4B"
MODEL_DIR = "/models/Qwen3.5-4B"
DOCS_DIR = "/docs"
SCALEDOWN_SECONDS = 5 * 60
MAX_MODEL_LEN = 16_384
# How long the page waits for the model. A cold start (loading the model) takes 1-3 minutes, so a
# question asked during it gets "waking up, try again" instead of hanging past Modal's web timeout.
MODEL_WAIT_SECONDS = 100
MAX_QUESTION_CHARS = 500
# Per web container, per day: a cap on GPU spend if the password leaks. The workspace spending limit
# in the Modal dashboard is the real backstop.
DAILY_QUESTION_LIMIT = 300

app = modal.App(APP_NAME)
# The weights were downloaded once for MAI600; this app only reads them (no create, no re-download).
weights = modal.Volume.from_name("mai600-qwen")
docs = modal.Volume.from_name("student-assistant-docs", create_if_missing=True)

model_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm>=0.17")
web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("fastapi[standard]", "pypdf>=5")
    .add_local_python_source("rag")
    .add_local_file("static/index.html", "/root/static/index.html")
)


@app.cls(
    image=model_image,
    # L4 first (cheapest, ~$0.80/h); if Modal has none free, fall back to A10 (~$1.10/h) then L40S.
    gpu=["L4", "A10", "L40S"],
    volumes={"/models": weights},
    scaledown_window=SCALEDOWN_SECONDS,
    min_containers=0,
    timeout=10 * 60,
)
class Model:
    @modal.enter()
    def load(self):
        """Load the model once per container, from the Volume (no download at start-up)."""
        from vllm import LLM

        self.llm = LLM(
            model=MODEL_DIR,
            max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=0.90,
            limit_mm_per_prompt={"image": 0, "video": 0},  # text only
        )

    def _generate(self, messages: list[dict], max_tokens: int) -> str:
        from vllm import SamplingParams

        params = SamplingParams(temperature=0.0, max_tokens=min(max_tokens, 800))
        output = self.llm.chat(
            messages,
            params,
            chat_template_kwargs={"enable_thinking": False},  # answer directly, no long reasoning
        )
        return output[0].outputs[0].text

    @modal.method()
    def generate(self, messages: list[dict], max_tokens: int = 400) -> str:
        return self._generate(messages, max_tokens)

    @modal.method()
    def ping(self) -> str:
        return self._generate([{"role": "user", "content": "Reply with the single word: ready"}], 5)


class ModelWaking(Exception):
    pass


def ask_model(messages: list[dict], max_tokens: int) -> str:
    """Send one prompt to the GPU Model; give up (not cancel) if it is still starting."""
    call = Model().generate.spawn(messages, max_tokens)
    try:
        return call.get(timeout=MODEL_WAIT_SECONDS)
    except (TimeoutError, modal.exception.TimeoutError) as exc:
        raise ModelWaking from exc


@app.function(
    image=web_image,
    volumes={DOCS_DIR: docs},
    secrets=[modal.Secret.from_name("student-assistant-password")],
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=5 * 60,
)
@modal.concurrent(max_inputs=20)
@modal.asgi_app(label=APP_NAME)
def web():
    from pathlib import Path

    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel

    import rag

    # Read the unit documents once per container. After `modal volume put`, redeploy (or wait for
    # the container to scale down) so the next container reads the new files.
    chunks = rag.load_chunks(DOCS_DIR)
    documents = sorted({c["document"] for c in chunks})
    page = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8").replace("{{UNIT_CODE}}", rag.UNIT_CODE)
    password = os.environ["CLASS_PASSWORD"]
    usage = {"day": "", "questions": 0}

    api = FastAPI(title="MAI500 student assistant", docs_url=None, redoc_url=None, openapi_url=None)

    class Login(BaseModel):
        password: str

    class Question(BaseModel):
        password: str
        question: str

    def check_password(given: str) -> None:
        if not hmac.compare_digest(given.encode(), password.encode()):
            time.sleep(1)  # slows down password guessing
            raise HTTPException(401, "That class password isn't right.")

    def count_question() -> None:
        today = datetime.now(UTC).date().isoformat()
        if usage["day"] != today:
            usage.update(day=today, questions=0)
        usage["questions"] += 1
        if usage["questions"] > DAILY_QUESTION_LIMIT:
            raise HTTPException(429, "The assistant has reached today's question limit. Please try again tomorrow.")

    @api.get("/", response_class=HTMLResponse)
    def index() -> str:
        return page

    @api.post("/api/login")
    def login(body: Login) -> dict:
        """Check the password and start the GPU loading in the background, so the first answer is faster."""
        check_password(body.password)
        Model().ping.spawn()
        return {"ok": True, "unit": rag.UNIT_CODE, "documents": documents}

    @api.post("/api/ask")
    def ask(body: Question) -> dict:
        # Questions are not logged or stored anywhere by this app.
        check_password(body.password)
        question = body.question.strip()
        if not question:
            raise HTTPException(422, "Please type a question.")
        if len(question) > MAX_QUESTION_CHARS:
            raise HTTPException(422, f"Please keep questions under {MAX_QUESTION_CHARS} characters.")
        if not chunks:
            raise HTTPException(503, "No unit documents have been uploaded yet.")
        count_question()
        started = time.perf_counter()
        try:
            result = rag.answer(question, chunks, ask_model)
        except ModelWaking:
            raise HTTPException(503, "The assistant is waking up (this takes 1-3 minutes). Please ask again in a minute.")
        return {**result, "seconds": round(time.perf_counter() - started, 1)}

    return api


@app.local_entrypoint()
def warm():
    """Wake the DEPLOYED model (not a temporary copy), so the demo's first question is fast."""
    deployed = modal.Cls.from_name(APP_NAME, "Model")
    print("Waking the deployed model (the first start loads it, about 1-3 minutes)...")
    print("Model says:", deployed().ping.remote())
