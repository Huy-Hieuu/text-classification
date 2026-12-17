"""Prompt-based classification with LLMs (Claude through the API, open models through transformers).

Every prediction is cached in ``results/predictions/<method>.json`` so the notebooks
re-run offline and only call a model for questions that are not cached yet.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from tqdm.auto import tqdm

from .data import LABEL_DESCRIPTIONS, LABELS, RESULTS_DIR

PREDICTIONS_DIR = RESULTS_DIR / "predictions"
LABEL_RE = re.compile(r"\b(" + "|".join(LABELS) + r")\b")


def system_prompt(examples: list[dict] | None = None) -> str:
    lines = [
        "You classify English questions by the type of answer they expect.",
        "Labels:",
        *(f"- {label}: {desc}" for label, desc in LABEL_DESCRIPTIONS.items()),
        "",
        f"Reply with exactly one label from {', '.join(LABELS)} and nothing else.",
    ]
    if examples:
        lines += ["", "Examples:"]
        lines += [f"Question: {e['text']}\nLabel: {e['label']}" for e in examples]
    return "\n".join(lines)


def user_prompt(question: str) -> str:
    return f"Question: {question}\nLabel:"


def parse_label(output: str) -> str:
    match = LABEL_RE.search(output.upper())
    return match.group(1) if match else "INVALID"


@dataclass
class Answer:
    raw: str
    cost_usd: float = 0.0


class ClaudeClient:
    """Claude via the ``claude`` CLI in headless mode (``claude -p``).

    The CLI calls the Anthropic API with the account already logged in on this machine,
    or with ``ANTHROPIC_API_KEY`` if that variable is set (see ``.env.sample``).
    Tools, MCP servers, user settings and session history are disabled so the request
    holds only our system prompt and the question.
    """

    def __init__(self, model: str = "haiku", timeout: int = 120):
        self.model = model
        self.timeout = timeout

    def __call__(self, system: str, user: str) -> Answer:
        cmd = [
            "claude", "-p", "--model", self.model, "--output-format", "json",
            "--system-prompt", system, "--tools", "", "--strict-mcp-config",
            "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence",
        ]
        out = subprocess.run(cmd, input=user, capture_output=True, text=True,
                             timeout=self.timeout, check=True, cwd="/tmp")
        payload = json.loads(out.stdout)
        if payload.get("is_error"):
            raise RuntimeError(payload.get("result"))
        return Answer(payload["result"], payload.get("total_cost_usd", 0.0))


class HFChatClient:
    """An open instruction-tuned model from the Hugging Face Hub, run locally with transformers.

    Meant for a CUDA GPU (e.g. Qwen/Qwen2.5-7B-Instruct in bf16 needs ~16 GB VRAM).
    Decoding is greedy and batched; prompts use the model's own chat template.
    """

    def __init__(self, model: str = "Qwen/Qwen2.5-7B-Instruct", batch_size: int = 32,
                 device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model = model
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.lm = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(self.device).eval()
        self.device_name = torch.cuda.get_device_name() if self.device == "cuda" else self.device

    def generate_many(self, system: str, users: list[str]) -> list[Answer]:
        import torch

        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": u}],
                tokenize=False, add_generation_prompt=True)
            for u in users
        ]
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        with torch.inference_mode():
            out = self.lm.generate(**batch, max_new_tokens=8, do_sample=False,
                                   pad_token_id=self.tokenizer.pad_token_id)
        new_tokens = out[:, batch["input_ids"].shape[1]:]
        return [Answer(t) for t in self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]


def classify(method: str, client, questions: list[str], examples: list[dict] | None = None,
             workers: int = 1) -> tuple[list[str], dict]:
    """Classify ``questions``; returns (labels, meta) and keeps the cache up to date.

    ``meta`` holds the model name, the accumulated wall-clock seconds and API cost of all
    runs that filled the cache, so cached reruns still report the original time/cost.
    """
    path = PREDICTIONS_DIR / f"{method}.json"
    cache = json.loads(path.read_text()) if path.exists() else {"meta": {}, "items": {}}
    meta, items = cache["meta"], cache["items"]
    system = system_prompt(examples)
    todo = [q for q in dict.fromkeys(questions) if q not in items]

    if todo:
        def run_batch(chunk: list[str]) -> list[tuple[str, Answer]]:
            return list(zip(chunk, client.generate_many(system, [user_prompt(q) for q in chunk])))

        def run(q: str) -> tuple[str, Answer]:
            for attempt in range(3):
                try:
                    return q, client(system, user_prompt(q))
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)

        start = time.time()
        if hasattr(client, "generate_many"):
            chunks = [todo[i:i + client.batch_size] for i in range(0, len(todo), client.batch_size)]
            results = (pair for chunk in tqdm(chunks, desc=method) for pair in run_batch(chunk))
        else:
            pool = ThreadPoolExecutor(workers)
            results = tqdm(pool.map(run, todo), total=len(todo), desc=method)
        for q, ans in results:
            items[q] = {"raw": ans.raw, "label": parse_label(ans.raw), "cost_usd": ans.cost_usd}
        meta.update(
            model=client.model,
            device=getattr(client, "device_name", "api"),
            system_prompt=system,
            seconds=meta.get("seconds", 0.0) + time.time() - start,
            cost_usd=sum(v["cost_usd"] for v in items.values()),
        )
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    return [items[q]["label"] for q in questions], meta


def is_cached(method: str, questions: list[str]) -> bool:
    path = PREDICTIONS_DIR / f"{method}.json"
    return path.exists() and set(questions) <= json.loads(path.read_text())["items"].keys()


def run_open_model(model_id: str, questions: list[str], examples: list[dict],
                   batch_size: int = 32) -> dict[str, tuple[list[str], dict]]:
    """Zero-shot and few-shot runs of one open model; the model is loaded only if a cache is missing."""
    short = model_id.split("/")[-1].lower()
    client = None
    results = {}
    for mode, shots in [("zero-shot", None), ("few-shot", examples)]:
        method = f"open_{short}_{mode}"
        if client is None and not is_cached(method, questions):
            client = HFChatClient(model_id, batch_size=batch_size)
        results[method] = classify(method, client, questions, shots)
    return results
