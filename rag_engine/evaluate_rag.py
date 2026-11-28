"""Evaluate retrieval quality of the RAG index.

    python evaluate_rag.py

Metrics (in-scope questions): hit@1, hit@3, hit@4, MRR.
A retrieved chunk is a hit when it comes from the expected source file AND its
text matches the question's key phrase (see eval/eval_questions.json).
Out-of-scope questions only report their top score, to show how well scores
separate answerable from unanswerable questions.
"""
import json
import re
import statistics
from collections import defaultdict

from config import BASE_DIR, CHUNKS_FILE, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
from retriever import search

EVAL_DIR = BASE_DIR / "eval"
QUESTIONS_FILE = EVAL_DIR / "eval_questions.json"
RESULTS_JSON = EVAL_DIR / "results.json"
REPORT_MD = EVAL_DIR / "report.md"
TOP_K = 4


def is_hit(result: dict, q: dict) -> bool:
    return result["source"].startswith(q["source"]) and bool(
        re.search(q["must_match"], result["text"], re.IGNORECASE | re.DOTALL)
    )


def check_answerable(questions: list[dict], chunks: list[dict]) -> list[str]:
    """Ground truth must exist: some chunk has to satisfy each question."""
    return [
        q["id"]
        for q in questions
        if not any(is_hit(c, q) for c in chunks)
    ]


def main():
    spec = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))

    unanswerable = check_answerable(spec["in_scope"], chunks)
    if unanswerable:
        print("Questions with NO matching chunk in the corpus (fix eval_questions.json):")
        print("  ", ", ".join(unanswerable))
        return

    rows = []
    for q in spec["in_scope"]:
        results = search(q["question"], top_k=TOP_K)
        rank = next((i for i, r in enumerate(results, 1) if is_hit(r, q)), None)
        rows.append({
            "id": q["id"], "topic": q["topic"], "question": q["question"],
            "expected_source": q["source"], "rank": rank,
            "top1_score": results[0]["score"] if results else 0.0,
            "retrieved": [f"{r['source']} p.{r['page']} ({r['score']})" for r in results],
        })

    oos = []
    for q in spec["out_of_scope"]:
        results = search(q["question"], top_k=TOP_K)
        oos.append({
            "id": q["id"], "question": q["question"],
            "top1_score": results[0]["score"] if results else 0.0,
            "top1": f"{results[0]['source']} p.{results[0]['page']}" if results else "-",
        })

    n = len(rows)
    hit = lambda k: sum(1 for r in rows if r["rank"] and r["rank"] <= k)
    metrics = {
        "n_questions": n,
        "hit@1": round(hit(1) / n, 3),
        "hit@3": round(hit(3) / n, 3),
        "hit@4": round(hit(4) / n, 3),
        "mrr": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3),
        "mean_top1_score_in_scope": round(statistics.mean(r["top1_score"] for r in rows), 3),
        "mean_top1_score_out_of_scope": round(statistics.mean(o["top1_score"] for o in oos), 3),
        "config": {"embedding_model": EMBEDDING_MODEL, "chunk_size": CHUNK_SIZE,
                   "chunk_overlap": CHUNK_OVERLAP, "top_k": TOP_K,
                   "n_chunks": len(chunks)},
    }

    by_topic = defaultdict(list)
    for r in rows:
        by_topic[r["topic"]].append(r)

    RESULTS_JSON.write_text(
        json.dumps({"metrics": metrics, "in_scope": rows, "out_of_scope": oos},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ---- Markdown report (paste into the technical report) -------------------
    md = [
        "# RAG evaluation", "",
        f"- Embedding model: `{EMBEDDING_MODEL}`",
        f"- Chunking: {CHUNK_SIZE} words, overlap {CHUNK_OVERLAP} ({len(chunks)} chunks indexed)",
        f"- Retrieval: cosine similarity, top-{TOP_K}", "",
        "## Retrieval metrics", "",
        "| Metric | Value |", "|---|---|",
        f"| Questions | {n} |",
        f"| Hit@1 | {metrics['hit@1']:.1%} |",
        f"| Hit@3 | {metrics['hit@3']:.1%} |",
        f"| Hit@4 | {metrics['hit@4']:.1%} |",
        f"| MRR | {metrics['mrr']} |", "",
        "## Per topic", "",
        "| Topic | Questions | Hit@4 |", "|---|---|---|",
    ]
    for topic, rs in by_topic.items():
        md.append(f"| {topic} | {len(rs)} | {sum(1 for r in rs if r['rank'])}/{len(rs)} |")
    md += ["", "## Per question", "",
           "| ID | Rank of first relevant chunk | Top-1 score | Question |", "|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['id']} | {r['rank'] or 'MISS'} | {r['top1_score']} | {r['question']} |")
    md += ["", "## Out-of-scope questions (no answer in the corpus)", "",
           "| ID | Top-1 score | Top-1 chunk | Question |", "|---|---|---|---|"]
    for o in oos:
        md.append(f"| {o['id']} | {o['top1_score']} | {o['top1']} | {o['question']} |")
    md += ["", f"Mean top-1 score: in-scope **{metrics['mean_top1_score_in_scope']}** "
               f"vs out-of-scope **{metrics['mean_top1_score_out_of_scope']}**.", ""]
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")

    # ---- console summary -----------------------------------------------------
    print(f"\nQuestions: {n}   chunks: {len(chunks)}")
    print(f"Hit@1 {metrics['hit@1']:.1%} | Hit@3 {metrics['hit@3']:.1%} | "
          f"Hit@4 {metrics['hit@4']:.1%} | MRR {metrics['mrr']}")
    print("\nMisses / rank>1:")
    for r in rows:
        if r["rank"] != 1:
            print(f"  {r['id']}  rank={r['rank'] or 'MISS'}  {r['question']}")
    print(f"\nTop-1 score  in-scope {metrics['mean_top1_score_in_scope']}  "
          f"out-of-scope {metrics['mean_top1_score_out_of_scope']}")
    for o in oos:
        print(f"  {o['id']}  {o['top1_score']}  {o['question']}")
    print(f"\nSaved: {RESULTS_JSON}\n       {REPORT_MD}")


if __name__ == "__main__":
    main()
