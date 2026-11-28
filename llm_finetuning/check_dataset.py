"""Sanity-check the dataset before spending GPU time: token lengths vs --max-seq.

    python check_dataset.py [--model Qwen/Qwen2.5-7B-Instruct] [--max-seq 2048]

Only the tokenizer is downloaded (a few MB). Run with the agent_orchestrator venv.
"""
import argparse
import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--max-seq", type=int, default=2048)
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
for name in ("train", "val"):
    rows = [json.loads(l) for l in (HERE / "data" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l]
    lens = sorted(
        len(tok(tok.apply_chat_template(r["messages"], tokenize=False))["input_ids"]) for r in rows)
    ans = [len(tok(r["messages"][2]["content"])["input_ids"]) for r in rows]
    over = sum(l > args.max_seq for l in lens)
    print(f"{name}: {len(rows)} examples | tokens min {lens[0]}  median {statistics.median(lens):.0f}  "
          f"p95 {lens[int(.95 * len(lens)) - 1]}  max {lens[-1]} | over {args.max_seq}: {over} "
          f"| answer tokens (the trained part) median {statistics.median(ans):.0f}")
