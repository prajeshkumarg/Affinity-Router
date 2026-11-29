"""Evaluate base vs. adapters on held-out data, through the same vLLM server we benchmark.

Tasks (all held out from training):
  sentiment  : FinGPT sentiment eval split (prepared/finance/eval.jsonl)  -> accuracy, macro-F1
  convfinqa  : ConvFinQA test split          (prepared/finance/eval.jsonl)  -> numeric accuracy
  humaneval  : OpenAI HumanEval, 164 problems (datasets/humaneval)          -> pass@1 (greedy)

Every model (base, finance, coding) runs every task, so the table also shows whether an adapter
helps only its own domain. Decoding is greedy (temperature 0).

Writes $AR_DATA/eval/<run>/{results.json, table.md, samples_<model>_<task>.jsonl}.

Usage (with a vLLM replica serving base + both adapters on --port):
    python -m finetune.eval_adapters --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import httpx
from datasets import load_from_disk

from finetune import paths

MODELS = ["base", "finance", "coding"]
LABELS = ["negative", "neutral", "positive"]
NUM = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")
CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)

HUMANEVAL_INSTRUCTION = (
    "Complete the following Python function. Reply with the complete function "
    "(including the signature) in a single ```python code block.\n\n```python\n{prompt}```"
)


# ---------- data ----------


def load_finance_eval() -> dict[str, list[dict]]:
    rows = [json.loads(line) for line in open(paths.prepared_dir() / "finance" / "eval.jsonl")]
    return {
        "sentiment": [r for r in rows if r["source"] == "sentiment"],
        "convfinqa": [r for r in rows if r["source"] == "convfinqa"],
    }


def load_humaneval() -> list[dict]:
    ds = load_from_disk(str(paths.datasets_dir() / "humaneval"))["test"]
    return [dict(r) for r in ds]


# ---------- scoring ----------


def parse_label(text: str) -> str | None:
    """First sentiment label mentioned in the reply."""
    hits = [(text.lower().find(lab), lab) for lab in LABELS if lab in text.lower()]
    return min(hits)[1] if hits else None


def macro_f1(golds: list[str], preds: list[str | None]) -> float:
    f1s = []
    for lab in LABELS:
        tp = sum(g == lab and p == lab for g, p in zip(golds, preds, strict=True))
        fp = sum(g != lab and p == lab for g, p in zip(golds, preds, strict=True))
        fn = sum(g == lab and p != lab for g, p in zip(golds, preds, strict=True))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def to_float(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def numbers_match(pred_text: str, ref_text: str) -> bool:
    """Last number in the reply vs. first number in the reference.

    Lenient on scale (0.21 vs 21%) and rounding (1% relative or 0.01 absolute).
    """
    ref_nums = [x for x in (to_float(m) for m in NUM.findall(ref_text)) if x is not None]
    pred_nums = [x for x in (to_float(m) for m in NUM.findall(pred_text)) if x is not None]
    if not ref_nums or not pred_nums:
        return False
    ref, pred = ref_nums[0], pred_nums[-1]
    for cand in (pred, pred * 100, pred / 100):
        if abs(cand - ref) <= max(0.01, 0.01 * abs(ref)):
            return True
    return False


def extract_code(reply: str, problem: dict) -> str:
    blocks = CODE_BLOCK.findall(reply)
    code = max(blocks, key=len) if blocks else reply
    if f"def {problem['entry_point']}" not in code:
        return problem["prompt"] + code  # model returned only the body
    imports = [ln for ln in problem["prompt"].splitlines() if ln.startswith(("import ", "from "))]
    return "\n".join(imports) + "\n" + code


def run_humaneval_case(code: str, problem: dict, timeout_s: float = 10.0) -> bool:
    """Execute generated code against the problem's tests in an isolated subprocess."""
    program = f"{code}\n\n{problem['test']}\n\ncheck({problem['entry_point']})\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prog.py"
        path.write_text(program)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(path)],
                cwd=tmp,
                capture_output=True,
                timeout=timeout_s,
                env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"},
            )
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False


# ---------- generation ----------


async def generate(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    model: str,
    messages: list[dict],
    max_tokens: int,
) -> str:
    async with sem:
        for attempt in range(3):
            try:
                r = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "temperature": 0,
                    },
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except (httpx.HTTPError, KeyError):
                if attempt == 2:
                    return ""
                await asyncio.sleep(2)
    return ""


async def run_task(client, sem, model: str, task: str, items: list[dict]) -> list[dict]:
    if task == "humaneval":
        msgs = [
            [{"role": "user", "content": HUMANEVAL_INSTRUCTION.format(prompt=p["prompt"])}]
            for p in items
        ]
        max_tokens = 512
    else:
        msgs = [r["prompt"] for r in items]
        max_tokens = 32 if task == "sentiment" else 256
    replies = await asyncio.gather(*(generate(client, sem, model, m, max_tokens) for m in msgs))
    return [{"item": it, "reply": rep} for it, rep in zip(items, replies, strict=True)]


def score(task: str, outputs: list[dict]) -> tuple[dict, list[dict]]:
    samples = []
    if task == "sentiment":
        golds = [o["item"]["completion"][0]["content"].strip().lower() for o in outputs]
        preds = [parse_label(o["reply"]) for o in outputs]
        for o, g, p in zip(outputs, golds, preds, strict=True):
            samples.append({"gold": g, "pred": p, "reply": o["reply"][:300]})
        acc = sum(g == p for g, p in zip(golds, preds, strict=True)) / len(golds)
        return {
            "n": len(golds),
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1(golds, preds), 4),
            "unparsed": sum(p is None for p in preds),
            "pred_dist": dict(Counter(str(p) for p in preds)),
        }, samples
    if task == "convfinqa":
        correct = []
        for o in outputs:
            ref = o["item"]["completion"][0]["content"]
            ok = numbers_match(o["reply"], ref)
            correct.append(ok)
            samples.append({"gold": ref, "correct": ok, "reply": o["reply"][-300:]})
        return {"n": len(correct), "accuracy": round(sum(correct) / len(correct), 4)}, samples
    # humaneval
    codes = [extract_code(o["reply"], o["item"]) for o in outputs]
    with ThreadPoolExecutor(max_workers=8) as pool:
        passed = list(pool.map(run_humaneval_case, codes, [o["item"] for o in outputs]))
    for o, ok in zip(outputs, passed, strict=True):
        samples.append({"task_id": o["item"]["task_id"], "passed": ok, "reply": o["reply"][:600]})
    return {"n": len(passed), "pass@1": round(sum(passed) / len(passed), 4)}, samples


def table(results: dict) -> str:
    lines = [
        "| Model | Sentiment acc | Sentiment macro-F1 | ConvFinQA acc | HumanEval pass@1 |",
        "|---|---|---|---|---|",
    ]
    for m in MODELS:
        r = results[m]
        lines.append(
            f"| {m} | {r['sentiment']['accuracy']:.3f} | {r['sentiment']['macro_f1']:.3f} "
            f"| {r['convfinqa']['accuracy']:.3f} | {r['humaneval']['pass@1']:.3f} |"
        )
    return "\n".join(lines)


async def main_async(args) -> None:
    finance = load_finance_eval()
    tasks = {
        "sentiment": finance["sentiment"],
        "convfinqa": finance["convfinqa"],
        "humaneval": load_humaneval(),
    }
    run = args.run or datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(os.environ["AR_DATA"]) / "eval" / run
    out_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(args.concurrency)
    results: dict = {m: {} for m in MODELS}
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{args.port}", timeout=600) as c:
        for model in MODELS:
            for task, items in tasks.items():
                outputs = await run_task(c, sem, model, task, items)
                metrics, samples = score(task, outputs)
                results[model][task] = metrics
                with open(out_dir / f"samples_{model}_{task}.jsonl", "w") as f:
                    for s in samples:
                        f.write(json.dumps(s, ensure_ascii=False) + "\n")
                print(f"[{model:7s}] {task:9s} {metrics}", flush=True)

    meta = {
        "base_model": paths.model_id(),
        "adapters": {
            d: os.path.realpath(paths.adapters_dir() / d / "current") for d in ("finance", "coding")
        },
        "decoding": "greedy, temperature 0",
        "results": results,
    }
    (out_dir / "results.json").write_text(json.dumps(meta, indent=2))
    md = table(results)
    (out_dir / "table.md").write_text(md + "\n")
    print("\n" + md + f"\n\nSaved to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--run", default=None, help="output folder name (default: timestamp)")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
