"""
evaluate.py
-----------
Evaluacija modela:
  - Recall@1, Recall@5, Recall@10
  - MRR (Mean Reciprocal Rank)
  - Poređenje modela od nule vs istreniranog modela
  - Ispis top grešaka

Rezultate čuva u results/metrics/metrics.json.

Pokretanje (iz korijena projekta):
    uv run python src/evaluate.py
"""

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import scipy  # noqa: F401 — must be in sys.modules before sentence_transformers on Python 3.14
import sklearn  # noqa: F401
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent

TEST_PATH      = ROOT / "data" / "processed" / "test_triplets.json"
CORPUS_PATH    = ROOT / "data" / "processed" / "corpus.json"
CHECKPOINT_DIR = ROOT / "models" / "checkpoint"
RESULTS_PATH   = ROOT / "results" / "metrics" / "metrics.json"

TOKENIZER_NAME = "bert-base-multilingual-cased"
KS             = [1, 5, 10]


def cosine_similarity_batch(
    query_embs: torch.Tensor, corpus_embs: torch.Tensor
) -> torch.Tensor:
    q = torch.nn.functional.normalize(query_embs, dim=1)
    c = torch.nn.functional.normalize(corpus_embs, dim=1)
    return q @ c.T


def compute_metrics(
    model: SentenceTransformer,
    test_triplets: list[dict],
    corpus_texts: list[str],
    ks: list[int],
) -> tuple[dict, list[dict]]:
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

    sim_matrix = cosine_similarity_batch(q_embs, c_embs)

    pos_indices = []
    for pos_text in positives:
        try:
            idx = corpus_texts.index(pos_text)
        except ValueError:
            idx = -1
        pos_indices.append(idx)

    reciprocal_ranks = []
    recall_at_k      = {k: 0 for k in ks}
    errors           = []

    for i, (pos_idx, query) in enumerate(zip(pos_indices, queries)):
        if pos_idx == -1:
            continue
        scores = sim_matrix[i]
        ranked = torch.argsort(scores, descending=True).tolist()
        rank   = ranked.index(pos_idx) + 1

        reciprocal_ranks.append(1.0 / rank)
        for k in ks:
            if rank <= k:
                recall_at_k[k] += 1

        if rank > ks[-1]:
            errors.append({
                "query":     query,
                "rank":      rank,
                "positive":  positives[i][:120] + "...",
                "retrieved": corpus_texts[ranked[0]][:120] + "...",
            })

    n = len(reciprocal_ranks)
    metrics = {
        "MRR": round(sum(reciprocal_ranks) / n, 4) if n else 0,
        **{f"Recall@{k}": round(recall_at_k[k] / n, 4) for k in ks},
        "n_evaluated": n,
    }
    return metrics, errors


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
            print(f"    Upit:    {e['query']}")
            print(f"    Rang:    {e['rank']}")
            print(f"    Vraćeno: {e['retrieved']}")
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

    if CHECKPOINT_DIR.exists():
        trained = evaluate_model(
            name          = "Model treniran od nule",
            model_path    = str(CHECKPOINT_DIR),
            test_triplets = test_triplets,
            corpus_texts  = corpus_texts,
        )
        all_results.append(trained)
    else:
        print(f"\n[!] Checkpoint nije pronađen u {CHECKPOINT_DIR} — pokreni train.py prvo.")

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Rezultati sačuvani u {RESULTS_PATH}")


if __name__ == "__main__":
    main()
