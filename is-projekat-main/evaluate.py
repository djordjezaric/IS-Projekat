"""
evaluate.py
-----------
Evaluacija i analiza grešaka:
  - Recall@1, Recall@5, Recall@10
  - MRR (Mean Reciprocal Rank)
  - Poređenje baznog modela vs fine-tuned modela
  - Ispis top grešaka (slučajeva sa najnižim rankom)

Rezultate čuva u results/metrics.json.

Pokretanje:
    python evaluate.py
"""

import json
import argparse
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

TEST_PATH      = Path("data/test_triplets.json")
CORPUS_PATH    = Path("data/corpus.json")
CHECKPOINT_DIR = Path("models/checkpoint")
RESULTS_PATH   = Path("results/metrics.json")

BASE_MODEL     = "distiluse-base-multilingual-cased-v1"
KS             = [1, 5, 10]


# ---------------------------------------------------------------------------
# Metrike
# ---------------------------------------------------------------------------

def cosine_similarity_batch(
    query_embs: torch.Tensor, corpus_embs: torch.Tensor
) -> torch.Tensor:
    """Vraća matricu sličnosti [n_queries x n_corpus]."""
    q = torch.nn.functional.normalize(query_embs, dim=1)
    c = torch.nn.functional.normalize(corpus_embs, dim=1)
    return q @ c.T


def compute_metrics(
    model: SentenceTransformer,
    test_triplets: list[dict],
    corpus_texts: list[str],
    ks: list[int],
) -> tuple[dict, list[dict]]:
    """
    Enkodira upite i korpus, za svaki upit pronalazi rang pozitivnog dokumenta.
    Vraća rečnik metrika i listu grešaka.
    """
    queries   = [t["query"]    for t in test_triplets]
    positives = [t["positive"] for t in test_triplets]

    print("  Enkodiranje upita...")
    q_embs = torch.tensor(
        model.encode(queries, show_progress_bar=True, convert_to_numpy=True)
    )

    print("  Enkodiranje korpusa...")
    c_embs = torch.tensor(
        model.encode(corpus_texts, show_progress_bar=True, convert_to_numpy=True)
    )

    sim_matrix = cosine_similarity_batch(q_embs, c_embs)  # [Q x C]

    # Za svaki upit pronađi indeks pozitivnog dokumenta u korpusu
    pos_indices = []
    for pos_text in positives:
        try:
            idx = corpus_texts.index(pos_text)
        except ValueError:
            idx = -1   # nije u korpusu (ne bi trebalo)
        pos_indices.append(idx)

    reciprocal_ranks = []
    recall_at_k      = {k: 0 for k in ks}
    errors           = []

    for i, (pos_idx, query) in enumerate(zip(pos_indices, queries)):
        if pos_idx == -1:
            continue

        scores = sim_matrix[i]
        ranked = torch.argsort(scores, descending=True).tolist()
        rank   = ranked.index(pos_idx) + 1   # 1-indeksiran

        reciprocal_ranks.append(1.0 / rank)

        for k in ks:
            if rank <= k:
                recall_at_k[k] += 1

        if rank > ks[-1]:
            errors.append({
                "query":    query,
                "rank":     rank,
                "positive": positives[i][:120] + "...",
                "retrieved": corpus_texts[ranked[0]][:120] + "...",
            })

    n = len(reciprocal_ranks)
    metrics = {
        "MRR":  round(sum(reciprocal_ranks) / n, 4) if n else 0,
        **{f"Recall@{k}": round(recall_at_k[k] / n, 4) for k in ks},
        "n_evaluated": n,
    }

    return metrics, errors


# ---------------------------------------------------------------------------
# Glavni tok
# ---------------------------------------------------------------------------

def evaluate_model(name: str, model_path: str, test_triplets, corpus_texts) -> dict:
    print(f"\n{'='*50}")
    print(f"Model: {name}")
    model = SentenceTransformer(model_path)
    metrics, errors = compute_metrics(model, test_triplets, corpus_texts, KS)
    print(f"  MRR:       {metrics['MRR']}")
    for k in KS:
        print(f"  Recall@{k:2}: {metrics[f'Recall@{k}']}")

    if errors:
        print(f"\n  Top greške (rang > {KS[-1]}):")
        for e in errors[:3]:
            print(f"    Upit:       {e['query']}")
            print(f"    Rang:       {e['rank']}")
            print(f"    Vraćeno:    {e['retrieved']}")
            print()

    return {"model": name, "metrics": metrics, "top_errors": errors[:5]}


def main():
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(TEST_PATH, encoding="utf-8") as f:
        test_triplets: list[dict] = json.load(f)

    with open(CORPUS_PATH, encoding="utf-8") as f:
        corpus: list[dict] = json.load(f)

    corpus_texts = [art["text"] for art in corpus]
    print(f"Test skup: {len(test_triplets)} tripleta | Korpus: {len(corpus_texts)} dokumenata")

    all_results = []

    # 1) Bazni model
    baseline = evaluate_model(
        name       = "Bazni model (pre treninga)",
        model_path = BASE_MODEL,
        test_triplets = test_triplets,
        corpus_texts  = corpus_texts,
    )
    all_results.append(baseline)

    # 2) Fine-tuned model (ako postoji checkpoint)
    if CHECKPOINT_DIR.exists():
        finetuned = evaluate_model(
            name       = "Fine-tuned model",
            model_path = str(CHECKPOINT_DIR),
            test_triplets = test_triplets,
            corpus_texts  = corpus_texts,
        )
        all_results.append(finetuned)

        # Delta
        bm = baseline["metrics"]
        fm = finetuned["metrics"]
        print("\n=== Poboljšanje posle fine-tuninga ===")
        for key in bm:
            if isinstance(bm[key], float):
                delta = fm[key] - bm[key]
                print(f"  {key}: {bm[key]} → {fm[key]}  (Δ {delta:+.4f})")
    else:
        print(f"\n[!] Checkpoint nije pronađen u {CHECKPOINT_DIR} — pokreni train.py prvo.")

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Rezultati sačuvani u {RESULTS_PATH}")


if __name__ == "__main__":
    main()