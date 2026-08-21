"""
build_triplets.py
-----------------
Generiše triplete (upit, pozitivan, negativan) iz corpus.json.

Strategija:
  - upit     = naslov članka
  - pozitivan = tekst istog članka
  - negativan = BM25 hard-negative (najsličniji članak koji NIJE pozitivan)
               ili nasumičan negativan ako BM25 ne pronađe kandidata

Skup se deli na train/test (90/10).
Rezultat čuva u data/triplets.json i data/test_triplets.json.

Pokretanje:
    python build_triplets.py
    python build_triplets.py --random-negatives   # isključi BM25
"""

import json
import random
import argparse
from pathlib import Path

from rank_bm25 import BM25Okapi
from tqdm import tqdm

INPUT_PATH       = Path("data/corpus.json")
OUTPUT_TRAIN     = Path("data/triplets.json")
OUTPUT_TEST      = Path("data/test_triplets.json")

TEST_RATIO       = 0.10
RANDOM_SEED      = 42
BM25_TOP_K       = 10   # uzimamo 2. rezultat BM25 kao hard-negative


def tokenize(text: str) -> list[str]:
    """Jednostavan tokenizer: lowercase + split po razmacima."""
    return text.lower().split()


def build_bm25(corpus: list[dict]) -> BM25Okapi:
    tokenized = [tokenize(art["title"] + " " + art["text"]) for art in corpus]
    return BM25Okapi(tokenized)


def get_hard_negative(
    query_tokens: list[str],
    positive_id: int,
    bm25: BM25Okapi,
    corpus: list[dict],
    top_k: int = BM25_TOP_K,
) -> dict:
    """
    Vraća BM25 hard-negative: najrelevantniji članak koji nije pozitivan.
    Ako nema kandidata, vraća nasumičan članak.
    """
    scores = bm25.get_scores(query_tokens)
    # Sortiraj indekse opadajuće po skoru
    ranked_ids = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    for idx in ranked_ids[:top_k]:
        if idx != positive_id:
            return corpus[idx]

    # Fallback — nasumičan
    candidates = [a for a in corpus if a["id"] != positive_id]
    return random.choice(candidates)


def build_triplets(corpus: list[dict], use_bm25: bool = True) -> list[dict]:
    bm25 = build_bm25(corpus) if use_bm25 else None
    triplets = []

    for art in tqdm(corpus, desc="Generisanje tripleta"):
        query    = art["title"]
        positive = art["text"]

        if use_bm25 and bm25 is not None:
            tokens   = tokenize(query)
            neg_art  = get_hard_negative(tokens, art["id"], bm25, corpus)
        else:
            candidates = [a for a in corpus if a["id"] != art["id"]]
            neg_art    = random.choice(candidates)

        triplets.append({
            "query":    query,
            "positive": positive,
            "negative": neg_art["text"],
        })

    return triplets


def main():
    parser = argparse.ArgumentParser(description="Generisanje tripleta")
    parser.add_argument(
        "--random-negatives",
        action="store_true",
        help="Koristi nasumične negative umesto BM25 hard-negativa",
    )
    args = parser.parse_args()

    random.seed(RANDOM_SEED)

    with open(INPUT_PATH, encoding="utf-8") as f:
        corpus: list[dict] = json.load(f)

    print(f"Učitano {len(corpus)} članaka iz korpusa")
    use_bm25 = not args.random_negatives
    print(f"Strategija negativnih: {'BM25 hard-negative' if use_bm25 else 'nasumičan'}")

    triplets = build_triplets(corpus, use_bm25=use_bm25)

    # Train/test split
    random.shuffle(triplets)
    n_test  = max(1, int(len(triplets) * TEST_RATIO))
    test    = triplets[:n_test]
    train   = triplets[n_test:]

    OUTPUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_TRAIN, "w", encoding="utf-8") as f:
        json.dump(train, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_TEST, "w", encoding="utf-8") as f:
        json.dump(test, f, ensure_ascii=False, indent=2)

    print(f"✓ Train tripleti: {len(train)}  →  {OUTPUT_TRAIN}")
    print(f"✓ Test  tripleti: {len(test)}   →  {OUTPUT_TEST}")


if __name__ == "__main__":
    main()
