"""Live demo: paste a traceback, get the top 5 ranked hints.

    uv run scripts/deep/demo.py --project scrapy --bug 27
    uv run scripts/deep/demo.py --project tornado --bug 2
    uv run scripts/deep/demo.py --project scrapy --bug 27 --model bm25

--model deep  : dense function-level retrieval (all-MiniLM-L6-v2)  [default]
--model bm25  : the BM25 keyword baseline, line-level

After the deep hints are shown, the user is asked whether to dismiss them.
If they dismiss, the system falls back to BM25 keyword search.

Deep scores are cosine similarity (0 to 1). BM25 scores are shown relative to
the top hit (top = 1.00); they are not probabilities and not comparable to the
deep scores.
"""

import argparse
import json
import os
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "baseline"))
sys.path.insert(0, str(ROOT / "scripts" / "data"))
sys.path.insert(0, str(ROOT / "scripts" / "deep"))
from run_baseline import BUGS_FILE, RUNS, traceback_query, tokens, load_jsonl  # noqa: E402
from run_deep_func import source_units, MODEL_NAME  # noqa: E402

TOP_K = 5
WEAK_THRESHOLD = 0.25


def get_bug(project, bug_id):
    for b in load_jsonl(BUGS_FILE):
        if b["project"] == project and b["bug_id"] == bug_id:
            return b
    raise SystemExit(f"bug {project} {bug_id} not found in bugs.jsonl")


def get_traceback(project, bug_id):
    run_file = RUNS / project / f"{bug_id}.json"
    if not run_file.exists():
        raise SystemExit(f"no run file for {project} {bug_id}")
    run = json.loads(run_file.read_text())
    return traceback_query(run)


def func_name(unit_text):
    """Pull the function name from a unit's first def line, or '' for module-level chunks."""
    for line in unit_text.splitlines():
        m = re.match(r"\s*(?:async\s+)?def\s+([A-Za-z_]\w*)", line)
        if m:
            return m.group(1)
    return ""


def demo_deep(query, bug):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME)
    units = source_units(bug["project"], bug["buggy_commit"])
    texts = [u[3] for u in units]
    unit_emb = model.encode(texts, normalize_embeddings=True, batch_size=128, show_progress_bar=False)
    q_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    scores = unit_emb @ q_emb
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    hits = []
    for i in order[:TOP_K]:
        f, s, e, text = units[i]
        name = func_name(text)
        label = f"{name}()" if name else "module-level code"
        hits.append((f, label, f"lines {s}-{e}", float(scores[i])))
    return hits


def demo_bm25(query, bug):
    from rank_bm25 import BM25Okapi
    from run_baseline import source_lines, K1, B
    lines = source_lines(bug["project"], bug["buggy_commit"])
    index = BM25Okapi([tokens(t) for _, _, t in lines], k1=K1, b=B)
    scores = index.get_scores(tokens(query))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    top = scores[order[0]] if len(order) and scores[order[0]] > 0 else 1.0
    hits = []
    for i in order[:TOP_K]:
        f, ln, _ = lines[i]
        hits.append((f, "", f"line {ln}", float(scores[i]) / top))  # relative to the top hit
    return hits


def print_deep(hits):
    for rank, (f, name, loc, score) in enumerate(hits, 1):
        where = f"{name}  in  {f}" if name else f"{f}"
        flag = "   [WEAK MATCH]" if score < WEAK_THRESHOLD else ""
        print(f"   {rank}. {where}")
        print(f"      {loc}   (match {score:.2f}){flag}")


def print_bm25(hits):
    for rank, (f, name, loc, score) in enumerate(hits, 1):
        print(f"   {rank}. {f}")
        print(f"      {loc}   (keyword score {score:.2f}, relative to top)")


def ask_dismiss():
    """Ask the user whether to dismiss the hints. Returns True if they dismiss."""
    try:
        answer = input("\nDo these hints look right? Dismiss them and fall back to "
                       "keyword search? [y/N]: ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--project", required=True)
    ap.add_argument("--bug", required=True)
    ap.add_argument("--model", choices=["deep", "bm25"], default="deep")
    args = ap.parse_args()

    bug = get_bug(args.project, args.bug)
    query = get_traceback(args.project, args.bug)

    deep = args.model == "deep"

    print("=" * 72)
    print(f"  DEBUG ASSISTANT   |   {args.project} bug {args.bug}   |   {args.model} model")
    print("=" * 72)
    print("\nTRACEBACK (what the developer pasted):\n")
    for line in query.strip().splitlines()[-12:]:
        print("   " + line)

    print("\n" + "=" * 72)
    print("Searching the codebase ...\n")

    if not deep:
        hits = demo_bm25(query, bug)
        print(f"TOP {len(hits)} HINTS:\n")
        print_bm25(hits)
        print("\n" + "=" * 72)
        return

    hits = demo_deep(query, bug)
    print(f"TOP {len(hits)} HINTS:\n")
    print_deep(hits)

    # ---- the user decides: keep the hints, or dismiss and fall back to BM25 ----
    if ask_dismiss():
        print("\n" + "=" * 72)
        print("Hints dismissed. Nothing was changed. Falling back to BM25 keyword search ...\n")
        bm25_hits = demo_bm25(query, bug)
        print(f"TOP {len(bm25_hits)} KEYWORD MATCHES:\n")
        print_bm25(bm25_hits)
    else:
        print("\nHints kept. Open the top function and check it.")

    print("\n" + "=" * 72)


if __name__ == "__main__":
    main()