"""
data_preparation.py
-------------------
Kompletna priprema podataka u tri koraka:
  1. Scraping  — skida vesti sa RTS i čuva u data/raw/raw_articles.json
  2. Cleaning  — čisti tekst i čuva u data/processed/corpus.json
  3. Triplets  — gradi triplete i čuva u data/processed/triplets.json i test_triplets.json

Pokretanje (iz korijena projekta):
    uv run python src/data_preparation.py                  # sva tri koraka
    uv run python src/data_preparation.py --skip-scrape    # preskoči scraping (podaci već postoje)
    uv run python src/data_preparation.py --no-diacritics  # ukloni dijakritiku
    uv run python src/data_preparation.py --random-negatives
"""

import json
import re
import time
import random
import argparse
import unicodedata
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent.parent

RAW_PATH        = ROOT / "data" / "raw"    / "raw_articles.json"
CORPUS_PATH     = ROOT / "data" / "processed" / "corpus.json"
TRIPLETS_PATH   = ROOT / "data" / "processed" / "triplets.json"
TEST_PATH       = ROOT / "data" / "processed" / "test_triplets.json"

# ─── Scraper constants ───────────────────────────────────────────────────────

SECTION_URLS = [
    "https://www.rts.rs/vesti/politika.html",
    "https://www.rts.rs/vesti/drustvo.html",
    "https://www.rts.rs/vesti/ekonomija.html",
    "https://www.rts.rs/vesti/svet.html",
    "https://www.rts.rs/vesti/hronika.html",
    "https://www.rts.rs/vesti/nauka.html",
    "https://www.rts.rs/vesti/tehnologija.html",
    "https://www.rts.rs/vesti/kultura.html",
    "https://www.rts.rs/vesti/zdravlje.html",
    "https://www.rts.rs/vesti/zivotna-sredina.html",
    "https://www.rts.rs/sport/fudbal.html",
    "https://www.rts.rs/sport/kosarka.html",
    "https://www.rts.rs/sport/tenis.html",
    "https://www.rts.rs/sport/odbojka.html",
    "https://www.rts.rs/sport/rukomet.html",
    "https://www.rts.rs/sport/vaterpolo.html",
    "https://www.rts.rs/sport/atletika.html",
    "https://www.rts.rs/sport/ostali-sportovi.html",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "sr,en;q=0.9",
}

MAX_REQUESTS           = 40
POSITION_STEP          = 10
DELAY                  = 1.5
MAX_CONSECUTIVE_ERRORS = 3
_ARTICLE_RE            = re.compile(r"/\d{5,}/")

# ─── Clean constants ─────────────────────────────────────────────────────────

MIN_TEXT_LENGTH  = 100
MIN_TITLE_LENGTH = 10

# ─── Triplets constants ───────────────────────────────────────────────────────

TEST_RATIO  = 0.10
RANDOM_SEED = 42
BM25_TOP_K  = 10


# =============================================================================
# KORAK 1: SCRAPING
# =============================================================================

def get_article_links(section_url: str, max_requests: int) -> list[str]:
    links: list[str] = []
    consecutive_errors = 0
    consecutive_empty  = 0

    for req in range(max_requests):
        position = req * POSITION_STEP
        url = section_url if position == 0 else f"{section_url}?position={position}"
        print(f"    [{req+1}/{max_requests}] position={position}")

        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            consecutive_errors = 0
        except requests.RequestException as e:
            print(f"  [!] Greška: {e}")
            consecutive_errors += 1
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                break
            time.sleep(DELAY)
            continue

        soup  = BeautifulSoup(resp.text, "html.parser")
        found: list[str] = []

        for article in soup.find_all("article"):
            a = article.find("a", href=True)
            if a:
                found.append(a["href"])

        if not found:
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if "/vesti/" in href or "/sport/" in href:
                    if href not in found:
                        found.append(href)

        if not found:
            break

        added = 0
        for href in found:
            if href.startswith("/"):
                href = "https://www.rts.rs" + href
            if href.startswith("https://www.rts.rs") and href not in links:
                links.append(href)
                added += 1

        print(f"    +{added} novih (ukupno {len(links)})")

        if added == 0 and found:
            consecutive_empty += 1
            if consecutive_empty >= 2:
                break
        else:
            consecutive_empty = 0

        time.sleep(DELAY)

    return links


def scrape_article(url: str) -> dict | None:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
    except requests.RequestException:
        return None

    soup = BeautifulSoup(resp.text, "html.parser")

    title_tag = (
        soup.find("h1", class_=lambda c: c and "title" in c.lower())
        or soup.find("h1")
    )
    title = title_tag.get_text(strip=True) if title_tag else ""

    lead_tag = soup.find(class_=lambda c: c and ("lead" in c.lower() or "perex" in c.lower()))
    lead     = lead_tag.get_text(strip=True) if lead_tag else ""

    content_tag = (
        soup.find("div", class_=lambda c: c and "article" in c.lower() and "body" in c.lower())
        or soup.find("div", class_=lambda c: c and "content" in c.lower())
        or soup.find("div", class_=lambda c: c and "text" in c.lower())
        or soup.find("article")
    )

    if content_tag:
        paragraphs = content_tag.find_all("p")
        body = " ".join(
            p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 20
        )
    else:
        body = ""

    full_text = (lead + " " + body).strip()
    if not title or len(full_text) < 80:
        return None

    parts    = [p for p in url.split("/") if p and p not in ("https:", "www.rts.rs")]
    category = parts[1] if len(parts) >= 2 else "ostalo"

    return {"url": url, "title": title, "text": full_text[:3000], "category": category}


def step_scrape():
    print("\n=== KORAK 1: Scraping RTS vesti ===")
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)

    existing: list[dict] = []
    seen_urls: set[str]  = set()
    if RAW_PATH.exists():
        with open(RAW_PATH, encoding="utf-8") as f:
            existing  = json.load(f)
        seen_urls = {a["url"] for a in existing}
        print(f"Postojećih članaka: {len(existing)} — dodajem samo nove")

    all_links: list[str] = []
    for section in SECTION_URLS:
        print(f"\n  Sekcija: {section}")
        all_links.extend(get_article_links(section, MAX_REQUESTS))

    all_links = list(dict.fromkeys(all_links))
    all_links = [l for l in all_links if _ARTICLE_RE.search(l) and l not in seen_urls]
    print(f"\nNovih URL-ova: {len(all_links)}")

    new_articles: list[dict] = []
    for url in tqdm(all_links, desc="Scraping"):
        art = scrape_article(url)
        if art:
            new_articles.append(art)
        time.sleep(DELAY)

    all_articles = existing + new_articles
    with open(RAW_PATH, "w", encoding="utf-8") as f:
        json.dump(all_articles, f, ensure_ascii=False, indent=2)

    print(f"✓ Sačuvano {len(all_articles)} članaka → {RAW_PATH}")


# =============================================================================
# KORAK 2: ČIŠĆENJE
# =============================================================================

def strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text)

def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def remove_diacritics(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))

def clean_text(text: str, no_diacritics: bool = False) -> str:
    text = strip_html(text)
    text = normalize_whitespace(text)
    if no_diacritics:
        text = remove_diacritics(text)
    return text

def is_valid(article: dict, no_diacritics: bool) -> bool:
    return (
        len(clean_text(article.get("title", ""), no_diacritics)) >= MIN_TITLE_LENGTH
        and len(clean_text(article.get("text", ""),  no_diacritics)) >= MIN_TEXT_LENGTH
    )


def step_clean(no_diacritics: bool = False):
    print("\n=== KORAK 2: Čišćenje korpusa ===")
    with open(RAW_PATH, encoding="utf-8") as f:
        raw_articles: list[dict] = json.load(f)
    print(f"Učitano {len(raw_articles)} sirovih članaka")

    cleaned: list[dict] = []
    seen_titles: set[str] = set()

    for art in raw_articles:
        if not is_valid(art, no_diacritics):
            continue
        title = clean_text(art["title"], no_diacritics)
        text  = clean_text(art["text"],  no_diacritics)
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

    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)

    print(f"Filtrirano/duplikati: {len(raw_articles) - len(cleaned)}")
    print(f"✓ Sačuvano {len(cleaned)} čistih članaka → {CORPUS_PATH}")


# =============================================================================
# KORAK 3: TRIPLETS
# =============================================================================

def tokenize(text: str) -> list[str]:
    return text.lower().split()

def build_bm25(corpus: list[dict]) -> BM25Okapi:
    tokenized = [tokenize(art["title"] + " " + art["text"]) for art in corpus]
    return BM25Okapi(tokenized)

def get_hard_negative(
    query_tokens: list[str], positive_id: int, bm25: BM25Okapi, corpus: list[dict]
) -> dict:
    scores    = bm25.get_scores(query_tokens)
    ranked_ids = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    for idx in ranked_ids[:BM25_TOP_K]:
        if idx != positive_id:
            return corpus[idx]
    candidates = [a for a in corpus if a["id"] != positive_id]
    return random.choice(candidates)


def step_build_triplets(use_bm25: bool = True):
    print("\n=== KORAK 3: Generisanje tripleta ===")
    with open(CORPUS_PATH, encoding="utf-8") as f:
        corpus: list[dict] = json.load(f)
    print(f"Učitano {len(corpus)} članaka")
    print(f"Strategija negativnih: {'BM25 hard-negative' if use_bm25 else 'nasumičan'}")

    bm25     = build_bm25(corpus) if use_bm25 else None
    triplets = []

    for art in tqdm(corpus, desc="Generisanje tripleta"):
        query    = art["title"]
        positive = art["text"]
        if use_bm25 and bm25 is not None:
            neg_art = get_hard_negative(tokenize(query), art["id"], bm25, corpus)
        else:
            candidates = [a for a in corpus if a["id"] != art["id"]]
            neg_art    = random.choice(candidates)
        triplets.append({"query": query, "positive": positive, "negative": neg_art["text"]})

    random.shuffle(triplets)
    n_test = max(1, int(len(triplets) * TEST_RATIO))
    test   = triplets[:n_test]
    train  = triplets[n_test:]

    with open(TRIPLETS_PATH, "w", encoding="utf-8") as f:
        json.dump(train, f, ensure_ascii=False, indent=2)
    with open(TEST_PATH, "w", encoding="utf-8") as f:
        json.dump(test, f, ensure_ascii=False, indent=2)

    print(f"✓ Train: {len(train)} tripleta → {TRIPLETS_PATH}")
    print(f"✓ Test:  {len(test)} tripleta  → {TEST_PATH}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Priprema podataka (scrape → clean → triplets)")
    parser.add_argument("--skip-scrape",      action="store_true", help="Preskoči scraping (podaci već postoje)")
    parser.add_argument("--no-diacritics",    action="store_true", help="Ukloni dijakritiku")
    parser.add_argument("--random-negatives", action="store_true", help="Nasumični negativi umjesto BM25")
    args = parser.parse_args()

    random.seed(RANDOM_SEED)

    if not args.skip_scrape:
        step_scrape()
    else:
        print("Preskačem scraping (--skip-scrape).")

    step_clean(no_diacritics=args.no_diacritics)
    step_build_triplets(use_bm25=not args.random_negatives)

    print("\n✓ Priprema podataka završena.")


if __name__ == "__main__":
    main()
