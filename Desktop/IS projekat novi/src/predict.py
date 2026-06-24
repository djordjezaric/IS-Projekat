"""
predict.py
----------
Interaktivno semantičko pretraživanje nad korpusom vesti.

Pokretanje (iz korijena projekta):
    uv run python src/predict.py          # model treniran od nule
    uv run python src/predict.py --top-k 10
"""

import json
import sys
import argparse
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import scipy  # noqa: F401 — must be in sys.modules before sentence_transformers on Python 3.14
import sklearn  # noqa: F401
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent

CORPUS_PATH    = ROOT / "data" / "processed" / "corpus.json"
CHECKPOINT_DIR = ROOT / "models" / "checkpoint"


def load_corpus(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def encode_corpus(model: SentenceTransformer, corpus: list[dict]) -> np.ndarray:
    texts = [art["title"] + " " + art["text"] for art in corpus]
    print(f"Enkodiranje {len(texts)} vesti u vektore...")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-9)


def search(
    query: str,
    model: SentenceTransformer,
    corpus: list[dict],
    corpus_embs: np.ndarray,
    top_k: int = 5,
) -> list[dict]:
    q_emb = model.encode([query], convert_to_numpy=True)
    q_emb = q_emb / np.maximum(np.linalg.norm(q_emb, axis=1, keepdims=True), 1e-9)
    scores  = (corpus_embs @ q_emb.T).flatten()
    top_ids = np.argsort(scores)[::-1][:top_k].tolist()

    return [
        {
            "rank":     rank,
            "score":    float(round(scores[idx], 4)),
            "title":    corpus[idx]["title"],
            "category": corpus[idx].get("category", ""),
            "url":      corpus[idx].get("url", ""),
            "snippet":  corpus[idx]["text"][:250],
        }
        for rank, idx in enumerate(top_ids, start=1)
    ]


def print_results(results: list[dict], query: str):
    print(f"\n{'─'*65}")
    print(f"  Tvoj upit: \"{query}\"")
    print(f"{'─'*65}")
    for r in results:
        print(f"\n  #{r['rank']}  Relevantnost: {r['score']:.4f}")
        print(f"  Naslov:     {r['title']}")
        print(f"  Kategorija: {r['category']}")
        print(f"  Link:       {r['url']}")
        print(f"  Isečak:     {r['snippet']}...")
    print(f"\n{'─'*65}\n")


def main():
    parser = argparse.ArgumentParser(description="Semantičko pretraživanje RTS vesti")
    parser.add_argument("--top-k", type=int, default=5, help="Broj rezultata (default: 5)")
    args = parser.parse_args()

    if not CHECKPOINT_DIR.exists():
        print(f"[!] Model nije pronađen u {CHECKPOINT_DIR}")
        print("    Pokreni train.py da istreniraš model.")
        return

    print(f"✓ Učitavam model iz {CHECKPOINT_DIR}")
    model  = SentenceTransformer(str(CHECKPOINT_DIR))
    corpus = load_corpus(CORPUS_PATH)
    print(f"✓ Učitano {len(corpus)} vesti iz korpusa")

    corpus_embs = encode_corpus(model, corpus)

    print("\n" + "="*65)
    print("  PRETRAŽIVANJE VESTI — kucaj šta hoćeš da pronađeš!")
    print("  Primjeri: 'izbori u Srbiji', 'Novak Đoković', 'poplava'")
    print("  Kucaj 'q' za izlaz.")
    print("="*65 + "\n")

    while True:
        try:
            query = input("Upit> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nDoviđenja!")
            break

        if not query:
            continue
        if query.lower() in {"q", "quit", "exit", "kraj", "izlaz"}:
            print("Doviđenja!")
            break

        results = search(query, model, corpus, corpus_embs, top_k=args.top_k)
        print_results(results, query)


if __name__ == "__main__":
    main()
