"""
clean.py
--------
Čisti sirove vesti iz data/raw_articles.json:
  - Uklanja HTML tagove (ako su ostali)
  - Normalizuje razmake i interpunkciju
  - Opcionalno uklanja dijakritiku (--no-diacritics)
  - Filtrira kratke/prazne tekstove
  - Deduplikuje po naslovu

Rezultat čuva u data/corpus.json.

Pokretanje:
    python clean.py
    python clean.py --no-diacritics
"""

import json
import re
import unicodedata
import argparse
from pathlib import Path

INPUT_PATH  = Path("data/raw_articles.json")
OUTPUT_PATH = Path("data/corpus.json")

MIN_TEXT_LENGTH = 100   # minimalni broj znakova u tekstu
MIN_TITLE_LENGTH = 10   # minimalni broj znakova u naslovu


# ---------------------------------------------------------------------------
# Pomoćne funkcije
# ---------------------------------------------------------------------------

def strip_html(text: str) -> str:
    """Uklanja HTML tagove iz teksta."""
    return re.sub(r"<[^>]+>", " ", text)


def normalize_whitespace(text: str) -> str:
    """Smanjuje višestruke razmake/prelaske reda na jedan razmak."""
    return re.sub(r"\s+", " ", text).strip()


def remove_diacritics(text: str) -> str:
    """Zamenjuje slova sa dijakriticima ASCII ekvivalentima."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def clean_text(text: str, no_diacritics: bool = False) -> str:
    text = strip_html(text)
    text = normalize_whitespace(text)
    if no_diacritics:
        text = remove_diacritics(text)
    return text


def is_valid(article: dict, no_diacritics: bool) -> bool:
    """Vraća True ako članak zadovoljava minimalne kriterijume kvaliteta."""
    title = clean_text(article.get("title", ""), no_diacritics)
    text  = clean_text(article.get("text",  ""), no_diacritics)
    return len(title) >= MIN_TITLE_LENGTH and len(text) >= MIN_TEXT_LENGTH


# ---------------------------------------------------------------------------
# Glavna logika
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Čišćenje korpusa vesti")
    parser.add_argument(
        "--no-diacritics",
        action="store_true",
        help="Ukloni dijakritiku iz tekstova (ć→c, š→s, ...)",
    )
    args = parser.parse_args()

    with open(INPUT_PATH, encoding="utf-8") as f:
        raw_articles: list[dict] = json.load(f)

    print(f"Učitano {len(raw_articles)} sirovih članaka")

    cleaned = []
    seen_titles: set[str] = set()

    for art in raw_articles:
        # Filtriraj nevalidne
        if not is_valid(art, args.no_diacritics):
            continue

        title = clean_text(art["title"], args.no_diacritics)
        text  = clean_text(art["text"],  args.no_diacritics)

        # Deduplikacija po čistom naslovu
        title_key = title.lower()
        if title_key in seen_titles:
            continue
        seen_titles.add(title_key)

        cleaned.append({
            "id":       len(cleaned),
            "url":      art.get("url", ""),
            "category": art.get("category", ""),
            "title":    title,
            "text":     text,
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)

    removed = len(raw_articles) - len(cleaned)
    print(f"Filtrirano/duplikati: {removed}")
    print(f"✓ Sačuvano {len(cleaned)} čistih članaka u {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
