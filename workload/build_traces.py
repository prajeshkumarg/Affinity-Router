"""Build multi-turn session traces, one JSONL file per finance:coding mix.

Trace format: one JSON object per line, one line per session:

    {
      "session_id": "s00042-fin",
      "domain": "finance" | "coding",
      "model": "finance" | "coding",          # LoRA adapter name served by vLLM
      "history": "replace" | "append",
      "turns": [{"user": "<text>", "max_tokens": 64}, ...],
      "doc_id": "<source document id>",
      "first_prompt_tokens": 1534
    }

How the load generator turns a session into requests:
  history = "replace": each turn is sent alone, messages = [{"role": "user", "content": user}].
      Finance sessions: every ConvFinQA turn already contains the report plus the Q&A history,
      so turn k+1's prompt starts with turn k's prompt (a growing shared prefix).
  history = "append": the conversation accumulates. Turn 1 is [user_1]; after the reply arrives,
      turn 2 is [user_1, assistant_reply_1, user_2], and so on (closed loop, real replies).
      Coding sessions: turn 1 holds the source excerpt, later turns are follow-up requests.

Sessions in a file are in arrival order and are consumed sequentially; session ids are unique
within a file. Same seed -> same traces.

Writes $AR_DATA/traces/mix_<fin>_<cod>.jsonl and $AR_DATA/traces/stats.json.

Usage:
    python -m workload.build_traces --config configs/workload.yaml
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import random
import statistics
import sys
from pathlib import Path

import yaml
from datasets import load_from_disk
from transformers import AutoTokenizer

from finetune import paths

CODING_TEMPLATES = [
    "Explain what `{name}` does, step by step, including its edge cases.",
    "Write pytest unit tests for `{name}` that cover normal and edge cases.",
    "Is there any input that `{name}` handles incorrectly or not at all? Suggest a fix.",
    "Add complete type hints and a clear docstring to `{name}`. Show the updated function.",
    "Rewrite `{name}` to be more readable without changing its behavior.",
    "What is the time and space complexity of `{name}`? Explain briefly.",
    "How would you change `{name}` to log what it is doing? Show the code.",
]


def n_tokens(tokenizer, messages: list[dict]) -> int:
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if not isinstance(ids, list):
        ids = ids["input_ids"]
    return len(ids)


# ---------------- finance ----------------


def finance_sessions(cfg: dict, tokenizer, budget: int) -> list[dict]:
    """Group consecutive ConvFinQA rows into conversations over one report."""
    root = paths.datasets_dir() / "fingpt_convfinqa"
    ds = load_from_disk(str(root))
    sessions: list[list[dict]] = []
    for split in ("test", "train"):
        groups: list[list[dict]] = []
        prev_input = ""
        for r in ds[split]:
            user = f"{r['instruction'].strip()}\n\n{r['input'].strip()}"
            # Same conversation iff this turn extends the previous turn's text.
            continues = (
                bool(prev_input)
                and r["input"].startswith(prev_input[:2000])
                and len(r["input"]) > len(prev_input)
            )
            if not continues:
                groups.append([])
            groups[-1].append({"user": user, "max_tokens": cfg["max_tokens"]})
            prev_input = r["input"]
        sessions += [g[: cfg["max_turns"]] for g in groups if len(g) >= cfg["min_turns"]]

    out = []
    for i, turns in enumerate(sessions):
        last = n_tokens(tokenizer, [{"role": "user", "content": turns[-1]["user"]}])
        if last + cfg["max_tokens"] > budget:
            continue
        first = n_tokens(tokenizer, [{"role": "user", "content": turns[0]["user"]}])
        out.append(
            {
                "domain": "finance",
                "model": "finance",
                "history": "replace",
                "turns": turns,
                "doc_id": f"convfinqa-{i}",
                "first_prompt_tokens": first,
            }
        )
    return out


# ---------------- coding ----------------


def stdlib_files() -> list[str]:
    files = sorted(glob.glob(os.path.join(sys.prefix, "lib", "python3.*", "*.py")))
    return [f for f in files if not os.path.basename(f).startswith(("_", "test"))]


def function_names(node: ast.AST) -> list[str]:
    names = []
    for n in ast.walk(node):
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and not n.name.startswith("__"):
            names.append(n.name)
    return names


def excerpts(path: str, lo: int, hi: int, min_funcs: int) -> list[tuple[str, list[str]]]:
    """Contiguous runs of top-level defs/classes whose source is lo..hi characters long."""
    try:
        src = Path(path).read_text()
        tree = ast.parse(src)
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return []
    lines = src.splitlines()
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef)]
    out = []
    for start in range(len(nodes)):
        chunk_nodes, size = [], 0
        for n in nodes[start:]:
            text = "\n".join(lines[n.lineno - 1 : n.end_lineno])
            if size + len(text) > hi:
                break
            chunk_nodes.append((n, text))
            size += len(text) + 2
        if size < lo:
            continue
        names = [nm for n, _ in chunk_nodes for nm in function_names(n)]
        names = list(dict.fromkeys(names))
        if len(names) >= min_funcs:
            out.append(("\n\n".join(t for _, t in chunk_nodes), names))
    return out


def coding_sessions(cfg: dict, tokenizer, budget: int, rng: random.Random) -> list[dict]:
    lo, hi = cfg["excerpt_chars"]
    out = []
    for path in stdlib_files():
        module = os.path.basename(path)[:-3]
        for j, (code, names) in enumerate(excerpts(path, lo, hi, cfg["min_functions"])):
            n_turns = rng.randint(cfg["min_turns"], cfg["max_turns"])
            asks = [(rng.choice(CODING_TEMPLATES), rng.choice(names)) for _ in range(n_turns)]
            questions = [t.format(name=n) for t, n in asks]
            first = (
                f"Here is an excerpt from the Python standard library module `{module}`:\n\n"
                f"```python\n{code}\n```\n\n{questions[0]}"
            )
            turns = [{"user": first, "max_tokens": cfg["max_tokens"]}]
            turns += [{"user": q, "max_tokens": cfg["max_tokens"]} for q in questions[1:]]
            first_tokens = n_tokens(tokenizer, [{"role": "user", "content": first}])
            # Worst case: every earlier reply hits its cap and stays in the history.
            worst = first_tokens + n_turns * (cfg["max_tokens"] + 40)
            if worst > budget:
                continue
            out.append(
                {
                    "domain": "coding",
                    "model": "coding",
                    "history": "append",
                    "turns": turns,
                    "doc_id": f"{module}-{j}",
                    "first_prompt_tokens": first_tokens,
                }
            )
    return out


# ---------------- traces ----------------


def build_trace(fin: list[dict], cod: list[dict], p_fin: float, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pools = {"finance": fin[:], "coding": cod[:]}
    for pool in pools.values():
        rng.shuffle(pool)
    idx = {"finance": 0, "coding": 0}
    trace = []
    for k in range(n):
        domain = "finance" if rng.random() < p_fin else "coding"
        pool = pools[domain]
        s = dict(pool[idx[domain] % len(pool)])  # wraps only if a pool is exhausted
        idx[domain] += 1
        s["session_id"] = f"s{k:05d}-{domain[:3]}"
        trace.append(s)
    return trace


def prefix_reuse(sessions: list[dict]) -> float | None:
    """Mean share of each replace-mode turn that repeats the previous turn's text verbatim."""
    ratios = []
    for s in sessions:
        if s["history"] != "replace":
            continue
        for a, b in zip(s["turns"], s["turns"][1:], strict=False):
            ratios.append(len(os.path.commonprefix([a["user"], b["user"]])) / len(b["user"]))
    return round(statistics.mean(ratios), 3) if ratios else None


def describe(sessions: list[dict]) -> dict:
    if not sessions:
        return {"n": 0}
    first = [s["first_prompt_tokens"] for s in sessions]
    turns = [len(s["turns"]) for s in sessions]
    return {
        "turn_prefix_reuse": prefix_reuse(sessions),
        "n": len(sessions),
        "turns_mean": round(statistics.mean(turns), 2),
        "first_prompt_tokens_mean": round(statistics.mean(first)),
        "first_prompt_tokens_p95": sorted(first)[int(0.95 * (len(first) - 1))],
        "unique_docs": len({s["doc_id"] for s in sessions}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/workload.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    rng = random.Random(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(str(paths.model_dir()))
    budget = cfg["max_model_len"] - 64  # small safety margin

    fin = finance_sessions(cfg["finance"], tokenizer, budget)
    cod = coding_sessions(cfg["coding"], tokenizer, budget, rng)
    print(f"pools: finance={len(fin)} sessions, coding={len(cod)} sessions")

    out_dir = Path(os.environ["AR_DATA"]) / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"seed": cfg["seed"], "pool_finance": describe(fin), "pool_coding": describe(cod)}
    for f_pct, c_pct in cfg["mixes"]:
        trace = build_trace(fin, cod, f_pct / 100, cfg["sessions_per_trace"], cfg["seed"] + f_pct)
        path = out_dir / f"mix_{f_pct}_{c_pct}.jsonl"
        with path.open("w") as f:
            for s in trace:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        n_fin = sum(s["domain"] == "finance" for s in trace)
        stats[path.stem] = {
            "sessions": len(trace),
            "finance_share": round(n_fin / len(trace), 3),
            "finance_pool_reuse": n_fin > len(fin),
            "coding_pool_reuse": len(trace) - n_fin > len(cod),
        }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
