"""Build the QLoRA instruction dataset: grounded answers over retrieved ESC passages.

Run with the agent_orchestrator virtual environment (it has the retriever + embedder):

    python build_dataset.py questions   # stage 1: a local LLM writes questions   (slow, resumable)
    python build_dataset.py assemble    # stage 2: retrieve -> answer -> check -> split

Every training example has exactly the format the platform sends at runtime
(same SYSTEM_PROMPT, same USER_TEMPLATE, same retrieval), so the fine-tuned model
is trained on the distribution it will see in production. Answers are EXTRACTIVE:
assembled from sentences of the retrieved passages with their citation tags, so
they are faithful by construction; each one must also pass the runtime guardrail.
"""
import json
import random
import re
import sys
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "agent_orchestrator"))

import rag_client                                           # noqa: E402
from agents.guardrails import DISCLAIMER, NOT_COVERED, check_grounding  # noqa: E402
from agents.knowledge_rag_agent import QUERY_HINTS, knowledge_rag_agent  # noqa: E402
from agents.prompts import SYSTEM_PROMPT, USER_TEMPLATE     # noqa: E402

CHUNKS_FILE = ROOT / "rag_engine" / "data" / "processed" / "chunks.json"
DATA_DIR = HERE / "data"
QUESTIONS_FILE = DATA_DIR / "questions.jsonl"
TRAIN_FILE = DATA_DIR / "train.jsonl"
VAL_FILE = DATA_DIR / "val.jsonl"
STATS_FILE = DATA_DIR / "dataset_stats.json"

OLLAMA_URL = "http://localhost:11434"
TEACHER_MODEL = "llama3:latest"       # local model used ONLY to phrase questions

SEED = 42
# New (French) documents are appended at the END so earlier selections stay identical.
CHUNKS_PER_SOURCE = {"ehaf194": 85, "ehad193": 85, "11175": 30, "11176": 25, "eschf": 5,
                     "S127979602300089X": 40, "Auscultation": 12}
MIN_TOP_SIM = 0.66                    # best sentence must be this similar to the question
MIN_SENT_SIM = 0.60                   # absolute floor for any extra sentence
SENT_MARGIN = 0.05                    # extra sentences must be within this of the best one
MIN_VAGUE_SIM = 0.70                  # vague questions: only cite clearly relevant sentences
N_VAGUE = 40
VAL_FRACTION = 0.10

# ----------------------------------------------------------------------------
# Sentence extraction / cleaning
# ----------------------------------------------------------------------------
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
REF_NUMBERS = re.compile(r"(?<=[a-z)])\.(\d{1,3}(?:[,–-]\d{1,3})*)(?=\s|$)")
BAD_SENT = re.compile(r"\bet al\b|doi|https?://|www\.|^(Figure|Table|Recommendation Table)\b|"
                      r"\w- \w|Downloaded|Copyright|©|"
                      r"Recommendations? (for|on|Table)|Vous voyez|cas concrets?|"
                      r"\b(Figure|Table|Tableau)\s+\d|[A-Za-z\)],\d{2,3}\b|"
                      r"^[A-Z]{4,}\b", re.IGNORECASE)
BAD_SENT_CASE = re.compile(r"^[A-ZÀ-Ý]{4,}\b")            # "CONCLUSION Les ..." headings
CLASS_PREFIX = re.compile(r"^(?:I{1,3}[ab]?)\s+[ABC]\s+(?=[A-Z])")  # "I C PCI should ..." table labels
REF_MARK = re.compile(r"\s\(\d{1,2}(?:[,–-]\d{1,2})*\)(?=[\s.,;]|$)")  # " (3)" footnote numbers


LIST_GLUE = re.compile(r":\s+[A-ZÀ-Ý]")                 # "aim to: Limit ... Avoid ..."
TITLE_GLUE = re.compile(r"(?:\b[A-Z][a-z]+\b ){4,}")              # run-together headings


def good_sentences(text: str) -> list[str]:
    out = []
    text = re.sub(r"\s+", " ", text.replace("•", " ")).strip()
    for s in SENT_SPLIT.split(text):
        s = REF_NUMBERS.sub(".", s).strip()
        s = REF_MARK.sub("", CLASS_PREFIX.sub("", s)).strip()
        words = s.split()
        if not s or BAD_SENT_CASE.search(s):
            continue
        if not 8 <= len(words) <= 45 or not s.endswith("."):
            continue
        if not s[0].isupper():                  # fragment cut at a chunk boundary
            continue
        if BAD_SENT.search(s) or LIST_GLUE.search(s) or TITLE_GLUE.search(s):
            continue
        letters = sum(c.isalpha() or c == " " for c in s)
        if letters / len(s) < 0.82:
            continue
        out.append(s)
    return out


def parse_context(context: str) -> list[tuple[str, str]]:
    """'[tag] text' blocks -> [(tag, text)]"""
    blocks = []
    for block in context.split("\n\n"):
        m = re.match(r"^\[(.+?\.pdf p\.\d+)\] (.*)$", block, re.DOTALL)
        if m:
            blocks.append((m.group(1), m.group(2)))
    return blocks


# ----------------------------------------------------------------------------
# Stage 1: questions from a local LLM
# ----------------------------------------------------------------------------
QUESTION_PROMPT = """Below is a passage from a European Society of Cardiology document.

PASSAGE:
{passage}

Write 2 different questions that a patient or a doctor might ask and that this passage \
answers. Rules: each question must be understandable WITHOUT seeing the passage (never \
say "the passage", "the text" or "according to"), 6 to 25 words, one per line, no \
numbering, no extra text."""
QUESTION_PROMPT_FR = """Voici un passage d'un document de cardiologie en français.

PASSAGE :
{passage}

Écris 2 questions différentes qu'un patient ou un médecin pourrait poser et auxquelles ce \
passage répond. Règles : chaque question doit être compréhensible SANS voir le passage \
(ne dis jamais « le passage », « le texte » ou « selon »), de 6 à 25 mots, une par ligne, \
sans numérotation, sans autre texte. Écris en français."""
BAD_Q = re.compile(r"passage|the text|this text|document|according to|mentioned|following|above|"
                   r"le texte|ce texte|selon|mentionn|ci-dessus|suivant", re.I)
FRENCH_SOURCES = ("S127979602300089X", "Auscultation")     # documents written in French


def ask_teacher(passage: str, french: bool = False) -> list[str]:
    prompt = (QUESTION_PROMPT_FR if french else QUESTION_PROMPT).format(passage=passage)
    r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=600, json={
        "model": TEACHER_MODEL, "stream": False,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": 0.7, "num_predict": 90},
    })
    r.raise_for_status()
    lines = [re.sub(r"^[\-\d.)\s*]+", "", l).strip() for l in r.json()["message"]["content"].splitlines()]
    return [l for l in lines if l.endswith("?") and 6 <= len(l.split()) <= 30 and not BAD_Q.search(l)]


def pick_chunks(chunks: list[dict], rng: random.Random) -> list[dict]:
    picked = []
    for prefix, n in CHUNKS_PER_SOURCE.items():
        pool = [c for c in chunks if c["source"].startswith(prefix) and len(good_sentences(c["text"])) >= 3]
        rng.shuffle(pool)
        picked += pool[:n]
    return picked


def stage_questions(limit: int | None = None):
    DATA_DIR.mkdir(exist_ok=True)
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    picked = pick_chunks(chunks, random.Random(SEED))[:limit]
    done = set()
    if QUESTIONS_FILE.exists():
        done = {json.loads(l)["chunk_id"] for l in QUESTIONS_FILE.read_text(encoding="utf-8").splitlines() if l}
    print(f"{len(picked)} chunks selected, {len(done)} already done")
    with open(QUESTIONS_FILE, "a", encoding="utf-8") as f:
        for i, c in enumerate(picked, 1):
            if c["chunk_id"] in done:
                continue
            try:
                qs = ask_teacher(c["text"], french=c["source"].startswith(FRENCH_SOURCES))
            except Exception as exc:
                print(f"  [{i}] teacher failed: {exc}")
                continue
            f.write(json.dumps({"chunk_id": c["chunk_id"], "source": c["source"],
                                "questions": qs}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  [{i}/{len(picked)}] {c['chunk_id'][:40]:40s} -> {len(qs)} questions")


# ----------------------------------------------------------------------------
# Stage 2: assemble examples
# ----------------------------------------------------------------------------
VAGUE_QUESTIONS = [
    "Is my heart recording normal?", "What does this result mean for my heart?",
    "Should I be worried about my heart sounds?", "Can you explain my heart sound analysis?",
    "What should I do next?", "Do I need further tests?", "Is my heartbeat healthy?",
    "What happens after an abnormal heart sound result?",
    "Does this mean I have a heart problem?", "Explain the result of my recording.",
]

# Questions the guidelines do not answer. Generic medicine / daily life: the
# runtime relevance gate stops the clearly off-topic ones, so only those that
# reach the LLM (gate passed) become training examples.
UNCOVERED_MEDICAL = [
    "What is the recommended dose of ibuprofen for a child with fever?",
    "How is type 2 diabetes treated with metformin?",
    "Which inhaler is best for asthma attacks?",
    "How long does a migraine usually last and how is it treated?",
    "What antibiotic is used for a sore throat?",
    "How is a broken wrist treated?",
    "What is the vaccination schedule for infants?",
    "How can I lower my cholesterol with diet alone?",
    "What are the symptoms of appendicitis?",
    "How is high blood sugar treated in pregnancy?",
    "What painkillers are safe to take with a stomach ulcer?",
    "How do I treat a burn at home?",
    "What is the best treatment for lower back pain?",
    "How is thyroid disease diagnosed?",
    "Which medicines treat depression?",
    "How much paracetamol can an adult take per day?",
    "What causes kidney stones and how are they removed?",
    "How is Kawasaki disease treated in children?",
    "How do I use a defibrillator on a child?",
    "What is the treatment for atrial septal defect in newborns?",
    "How is Lyme disease treated?",
    "What blood pressure target applies to teenagers?",
    "Which diet is best for losing weight quickly?",
    "How often should an adult have a dental check-up?",
    "What are the side effects of statins in children?",
    "How is anaemia treated during pregnancy?",
    "What are the symptoms of the flu?",
    "How is sleep apnoea treated?",
    "Which vitamins should I take every day?",
    "How is malaria prevented when travelling?",
]


def random_audio(rng: random.Random) -> tuple[str, float]:
    if rng.random() < 0.7:
        return "pathological", round(rng.uniform(0.55, 0.99), 2)
    return "normal", round(rng.uniform(0.01, 0.45), 2)


def build_messages(pred: str, prob: float, question: str, context: str, answer: str) -> dict:
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(
            prediction=pred, probability=prob, question=question, context=context)},
        {"role": "assistant", "content": answer},
    ]}


def run_agent(pred: str, question: str) -> dict:
    return knowledge_rag_agent({"prediction": pred, "user_question": question})


def extractive_answer(question_for_ranking: str, context: str, audio_sentence: str = "",
                      min_top: float = MIN_TOP_SIM):
    """-> (answer text, number of supporting sentences) or None."""
    candidates = []
    for tag, text in parse_context(context):
        for s in good_sentences(text):
            candidates.append((tag, s))
    if not candidates:
        return None
    emb = rag_client._embedder()
    q = emb.encode(rag_client.QUERY_PREFIX + question_for_ranking, normalize_embeddings=True)
    vecs = emb.encode([s for _, s in candidates], normalize_embeddings=True)
    sims = vecs @ q
    order = sorted(range(len(candidates)), key=lambda i: -sims[i])
    best = float(sims[order[0]])
    if best < min_top:
        return None
    floor = max(MIN_SENT_SIM, best - SENT_MARGIN)
    chosen, seen = [], set()
    for i in order:
        tag, s = candidates[i]
        if sims[i] < floor or len(chosen) == 3:
            continue
        if any(s in t or t in s for t in seen):      # same sentence, or one inside the other
            continue
        seen.add(s)
        chosen.append((tag, s))
    parts = [f"{s[:-1]} [{tag}]." for tag, s in chosen]
    if not chosen:
        return None
    if len(chosen) == 1:
        french = chosen[0][0].startswith(FRENCH_SOURCES)
        parts.append("Les passages retrouvés ne donnent pas plus de détails à ce sujet."
                     if french else "The retrieved passages do not give further detail on this.")
    body = " ".join(parts)
    return (f"{audio_sentence} {body}".strip() + f" {DISCLAIMER}"), len(chosen)


def audio_sentence(pred: str, prob: float) -> str:
    return (f"The audio analysis classified the recording as {pred} "
            f"(probability of pathological sound: {prob:.2f}); this is an automated "
            f"classification and does not identify any specific condition.")


def stage_assemble():
    rng = random.Random(SEED)
    examples, rejected = [], {"no_retrieval": 0, "weak_answer": 0, "guardrail": 0}

    def accept(kind, group, pred, prob, question, state, answer):
        problems = check_grounding(answer, state["sources"], state["medical_context"],
                                   allowed_numbers=(f"{prob:.2f}", f"{prob:.1f}"))
        if problems:
            rejected["guardrail"] += 1
            return
        examples.append({"kind": kind, "group": group,
                         **build_messages(pred, prob, question, state["medical_context"], answer)})

    # --- A. specific questions generated from passages ------------------------
    rows = [json.loads(l) for l in QUESTIONS_FILE.read_text(encoding="utf-8").splitlines() if l]
    print(f"A. specific questions from {len(rows)} passages")
    for row in rows:
        for q in row["questions"]:
            pred, prob = random_audio(rng)
            state = run_agent(pred, q)
            if not state["sources"]:
                rejected["no_retrieval"] += 1
                continue
            built = extractive_answer(q, state["medical_context"])
            if built is None:
                rejected["weak_answer"] += 1
                continue
            accept("specific", row["chunk_id"], pred, prob, q, state, built[0])

    # --- B. vague questions about the recording --------------------------------
    print(f"B. {N_VAGUE} vague questions about the recording")
    for i in range(N_VAGUE):
        q = VAGUE_QUESTIONS[i % len(VAGUE_QUESTIONS)]
        pred, prob = random_audio(rng)
        state = run_agent(pred, q)
        if not state["sources"]:
            rejected["no_retrieval"] += 1
            continue
        # The guidelines cannot interpret a recording, so the honest answer is the audio
        # result (as an automated classification) plus "not enough information" - no
        # stray citation that would suggest a specific disease.
        answer = f"{audio_sentence(pred, prob)} {NOT_COVERED} {DISCLAIMER}"
        accept("vague", f"vague-{i}", pred, prob, q, state, answer)

    # --- C. questions the guidelines do not answer -----------------------------
    print(f"C. {len(UNCOVERED_MEDICAL)} not-covered questions (only those passing the gate)")
    for i, q in enumerate(UNCOVERED_MEDICAL):
        for _ in range(2):                                   # two audio variants each
            pred, prob = random_audio(rng)
            state = run_agent(pred, q)
            if not state["sources"]:                         # stopped by the gate: no LLM call
                continue
            accept("not_covered", f"unc-{i}", pred, prob, q, state, f"{NOT_COVERED} {DISCLAIMER}")

    # --- split (by group, so one passage never sits in both train and val) ------
    groups = sorted({e["group"] for e in examples})
    rng.shuffle(groups)
    val_groups = set(groups[: max(1, int(len(groups) * VAL_FRACTION))])
    train = [e for e in examples if e["group"] not in val_groups]
    val = [e for e in examples if e["group"] in val_groups]
    for path, items in ((TRAIN_FILE, train), (VAL_FILE, val)):
        path.write_text("\n".join(json.dumps({"messages": e["messages"]}, ensure_ascii=False)
                                  for e in items) + "\n", encoding="utf-8")

    (DATA_DIR / "val_meta.jsonl").write_text(
        "\n".join(json.dumps({"kind": e["kind"], "group": e["group"]}) for e in val) + "\n",
        encoding="utf-8")

    kinds = lambda items: {k: sum(e["kind"] == k for e in items) for k in ("specific", "vague", "not_covered")}
    stats = {"train": len(train), "val": len(val), "train_kinds": kinds(train),
             "val_kinds": kinds(val), "rejected": rejected}
    STATS_FILE.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))

    print("\n--- samples ---")
    for kind in ("specific", "vague", "not_covered"):
        e = next((x for x in train if x["kind"] == kind), None)
        if e:
            u = e["messages"][1]["content"]
            print(f"\n[{kind}] {u.split('QUESTION: ')[1].splitlines()[0]}")
            print("  ->", e["messages"][2]["content"][:420])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "questions":
        stage_questions(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif cmd == "assemble":
        stage_assemble()
    else:
        print(__doc__)
