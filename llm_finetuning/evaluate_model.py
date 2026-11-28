"""Measure an Ollama model on the validation set with the runtime guardrail.

    python evaluate_model.py --model qwen2.5:3b            # baseline
    python evaluate_model.py --model cardio-qwen           # after fine-tuning

Reports, per question kind, how often the answer passes the grounding guardrail, and for
'not_covered' questions how often the model correctly says the guidelines do not cover it.
Run it with the agent_orchestrator virtual environment.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent_orchestrator"))
from agents.guardrails import NOT_COVERED, check_grounding, normalise   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--val", default=str(HERE / "data" / "val.jsonl"))
p.add_argument("--meta", default=str(HERE / "data" / "val_meta.jsonl"))
p.add_argument("--url", default="http://localhost:11434")
p.add_argument("--limit", type=int, default=None)
p.add_argument("--out", default=None)
args = p.parse_args()

rows = [json.loads(l) for l in Path(args.val).read_text(encoding="utf-8").splitlines() if l]
meta = [json.loads(l) for l in Path(args.meta).read_text(encoding="utf-8").splitlines() if l]
rows = rows[: args.limit]

import re   # noqa: E402
stats = {}
details = []
t0 = time.time()
for row, m in zip(rows, meta):
    system, user, _ = row["messages"]
    r = httpx.post(f"{args.url}/api/chat", timeout=900, json={
        "model": args.model, "stream": False, "messages": [system, user],
        "options": {"temperature": 0, "num_ctx": 4096}})
    r.raise_for_status()
    answer = normalise(r.json()["message"]["content"].strip())

    ctx = user["content"].split("CONTEXT:\n", 1)[1]
    sources = re.findall(r"^\[(.+?\.pdf p\.\d+)\]", ctx, re.MULTILINE)
    prob = re.search(r"probability of pathological sound: ([\d.]+)", user["content"])
    allowed = (prob.group(1),) if prob else ()
    problems = check_grounding(answer, sources, ctx, allowed_numbers=allowed)

    kind = m["kind"]
    s = stats.setdefault(kind, {"n": 0, "grounded": 0, "refused": 0})
    s["n"] += 1
    s["grounded"] += not problems
    s["refused"] += NOT_COVERED in answer
    details.append({"kind": kind, "problems": problems, "answer": answer})

print(f"\nModel: {args.model}   examples: {len(rows)}   time: {time.time() - t0:.0f}s\n")
print(f"{'kind':12s} {'n':>4s} {'grounded':>9s} {'refused':>8s}")
for kind, s in stats.items():
    print(f"{kind:12s} {s['n']:4d} {s['grounded'] / s['n']:9.0%} {s['refused'] / s['n']:8.0%}")
print("\ngrounded = passes the runtime guardrail (valid citations, no invented numbers, one disclaimer, ...)")
print("refused  = says the guidelines do not cover it (should be ~100% for not_covered, low elsewhere)")
if args.out:
    Path(args.out).write_text(json.dumps({"model": args.model, "stats": stats,
                                          "details": details}, ensure_ascii=False, indent=2), encoding="utf-8")
