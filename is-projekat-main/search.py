"""
search.py
---------
Interaktivno semantičko pretraživanje nad korpusom vesti.

===============================================================
  OVDE UNOSIŠ ŠTA HOĆEŠ DA PRETRAŽIŠ:
  Nakon pokretanja, program ispiše "Upit>" i tu kucaš bilo šta,
  npr:
      Upit> izbori u Srbiji
      Upit> ekonomska kriza i inflacija
      Upit> Novak Đoković
      Upit> rat u Ukrajini posledice
  Program vraća Top-5 najrelevantnijih vesti sa skorovima.
  Kucaj "q" ili "kraj" za izlaz.
===============================================================

Pokretanje:
    uv run python search.py                  # fine-tuned model (posle treninga)
    uv run python search.py --model base     # bazni model (bez treninga)
    uv run python search.py --top-k 10       # vrati Top-10 umesto Top-5
"""

import json
import argparse
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

CORPUS_PATH    = Path("data/corpus.json")
CHECKPOINT_DIR = Path("models/checkpoint")
BASE_MODEL     = "distiluse-base-multilingual-cased-v1"


def load_corpus(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def encode_corpus(model: SentenceTransformer, corpus: list[dict]) -> np.ndarray:
    """Enkodira sve vesti u vektore (radi samo jednom pri pokretanju)."""
    texts = [art["title"] + " " + art["text"] for art in corpus]
    print(f"Enkodiranje {len(texts)} vesti u vektore... (može potrajati ~30s)")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    # L2 normalizacija za brzi kosinusni dot-product
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-9)


def search(
    query: str,
    model: SentenceTransformer,
    corpus: list[dict],
    corpus_embs: np.ndarray,
    top_k: int = 5,
) -> list[dict]:
    """Pronalazi top_k najrelevantnijih vesti za dati upit."""
    # Enkodira tvoj upit u vektor
    q_emb = model.encode([query], convert_to_numpy=True)
    q_emb = q_emb / np.maximum(np.linalg.norm(q_emb, axis=1, keepdims=True), 1e-9)

    # Računa sličnost tvog upita sa svakom vešću
    scores = (corpus_embs @ q_emb.T).flatten()

    # Sortira i uzima top_k
    top_ids = np.argsort(scores)[::-1][:top_k].tolist()

    results = []
    for rank, idx in enumerate(top_ids, start=1):
        art = corpus[idx]
        results.append({
            "rank":     rank,
            "score":    float(round(scores[idx], 4)),
            "title":    art["title"],
            "category": art.get("category", ""),
            "url":      art.get("url", ""),
            "snippet":  art["text"][:250],
        })
    return results


def print_results(results: list[dict], query: str):
    print(f"\n{'─'*65}")
    print(f"  Tvoj upit: \"{query}\"")
    print(f"{'─'*65}")
    for r in results:
        print(f"\n  #{r['rank']}  Relevantnost: {r['score']:.4f}")
        print(f"  Naslov:    {r['title']}")
        print(f"  Kategorija:{r['category']}")
        print(f"  Link:      {r['url']}")
        print(f"  Isečak:    {r['snippet']}...")
    print(f"\n{'─'*65}\n")


def main():
    parser = argparse.ArgumentParser(description="Semantičko pretraživanje RTS vesti")
    parser.add_argument(
        "--model",
        choices=["finetuned", "base"],
        default="finetuned",
        help="Koji model koristiti (default: finetuned)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Koliko rezultata prikazati (default: 5)",
    )
    args = parser.parse_args()

    # Odabir modela
    if args.model == "finetuned" and CHECKPOINT_DIR.exists():
        model_path = str(CHECKPOINT_DIR)
        print(f"✓ Koristim fine-tuned model iz {CHECKPOINT_DIR}")
    else:
        model_path = BASE_MODEL
        if args.model == "finetuned":
            print(f"[!] Fine-tuned model ne postoji još — koristim bazni model")
            print(f"    (Pokreni train.py da istreniraš model)")
        print(f"✓ Koristim bazni model: {BASE_MODEL}")

    model  = SentenceTransformer(model_path)
    corpus = load_corpus(CORPUS_PATH)
    print(f"✓ Učitano {len(corpus)} vesti iz korpusa")

    corpus_embs = encode_corpus(model, corpus)

    # ---------------------------------------------------------------
    print("\n" + "="*65)
    print("  PRETRAŽIVANJE VESTI — kucaj šta hoćeš da pronađeš!")
    print("  Primeri upita:")
    print("    > izbori u Srbiji")
    print("    > ekonomska kriza inflacija")
    print("    > Novak Đoković tenis")
    print("    > poplava vanredna situacija")
    print("  Kucaj 'q' ili 'kraj' za izlaz.")
    print("="*65 + "\n")
    # ---------------------------------------------------------------

    while True:
        try:
            query = input("Upit> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nDoviđenja!")
            break

        if not query:
            print("  (Unesite neki tekst za pretragu)")
            continue

        if query.lower() in {"q", "quit", "exit", "kraj", "izlaz"}:
            print("Doviđenja!")
            break

        results = search(query, model, corpus, corpus_embs, top_k=args.top_k)
        print_results(results, query)


if __name__ == "__main__":
    main()