"""
scraper.py
----------
Skida naslove i tekstove vesti sa RTS sajta (rts.rs).
Čuva sirove podatke u data/raw_articles.json.

Pokretanje:
    uv run python scraper.py              # prepiše ceo fajl
    uv run python scraper.py --append     # dodaje na postojeće (preskače već preuzete URL-ove)
"""

import json
import re
import time
import argparse
import requests
from bs4 import BeautifulSoup
from pathlib import Path
from tqdm import tqdm

SECTION_URLS = [
    # ---- Vesti ----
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
    # ---- Sport ----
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

OUTPUT_PATH = Path("data/raw_articles.json")
MAX_REQUESTS = 40       # maksimalan broj zahteva po sekciji
POSITION_STEP = 10      # RTS listing prikazuje ~10 članaka po poziciji
DELAY = 1.5
MAX_CONSECUTIVE_ERRORS = 3

# Pravi RTS članci imaju numerički ID u putanji (npr. /5974344/)
_ARTICLE_RE = re.compile(r"/\d{5,}/")


def get_article_links(section_url: str, max_requests: int) -> list[str]:
    """
    Prikuplja linkove ka člancima iz sekcije koristeći RTS ?position=N paginaciju.
    Svaki zahtev pomera poziciju za POSITION_STEP unazad u arhivi.
    """
    links: list[str] = []
    consecutive_errors = 0
    consecutive_empty = 0  # zahtevi koji nisu doneli ni jedan novi link

    for req in range(max_requests):
        position = req * POSITION_STEP
        url = section_url if position == 0 else f"{section_url}?position={position}"
        print(f"    [{req+1}/{max_requests}] position={position} → {url}")

        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            consecutive_errors = 0
        except requests.RequestException as e:
            print(f"  [!] Greška (position={position}): {e}")
            consecutive_errors += 1
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print(f"  [!] {MAX_CONSECUTIVE_ERRORS} greške za redom — zaustavljam sekciju")
                break
            time.sleep(DELAY)
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        found: list[str] = []

        # Pokušaj 1: <article> tagovi
        for article in soup.find_all("article"):
            a = article.find("a", href=True)
            if a:
                found.append(a["href"])

        # Pokušaj 2: svi linkovi sa /vesti/ ili /sport/ u putanji
        if not found:
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if "/vesti/" in href or "/sport/" in href:
                    if href not in found:
                        found.append(href)

        if not found:
            print(f"  [!] Nema linkova — zaustavljam sekciju")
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
                print(f"  [!] Kraj arhive — nema novih linkova")
                break
        else:
            consecutive_empty = 0

        time.sleep(DELAY)

    return links


def scrape_article(url: str) -> dict | None:
    """Preuzima jedan članak sa RTS-a."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"  [!] Nije moguće preuzeti {url}: {e}")
        return None

    soup = BeautifulSoup(resp.text, "html.parser")

    title_tag = (
        soup.find("h1", class_=lambda c: c and "title" in c.lower())
        or soup.find("h1")
    )
    title = title_tag.get_text(strip=True) if title_tag else ""

    lead_tag = soup.find(class_=lambda c: c and ("lead" in c.lower() or "perex" in c.lower()))
    lead = lead_tag.get_text(strip=True) if lead_tag else ""

    content_tag = (
        soup.find("div", class_=lambda c: c and "article" in c.lower() and "body" in c.lower())
        or soup.find("div", class_=lambda c: c and "content" in c.lower())
        or soup.find("div", class_=lambda c: c and "text" in c.lower())
        or soup.find("article")
    )

    if content_tag:
        paragraphs = content_tag.find_all("p")
        body = " ".join(
            p.get_text(strip=True)
            for p in paragraphs
            if len(p.get_text(strip=True)) > 20
        )
    else:
        body = ""

    full_text = (lead + " " + body).strip()

    if not title or len(full_text) < 80:
        return None

    # Kategorija: drugi segment putanje (politika, drustvo, fudbal, kosarka...)
    parts = [p for p in url.split("/") if p and p not in ("https:", "www.rts.rs")]
    category = parts[1] if len(parts) >= 2 else "ostalo"

    return {
        "url":      url,
        "title":    title,
        "text":     full_text[:3000],
        "category": category,
    }


def main():
    parser = argparse.ArgumentParser(description="RTS scraper")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Dodaj na postojeće članke — preskače već preuzete URL-ove",
    )
    args = parser.parse_args()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    existing: list[dict] = []
    seen_urls: set[str] = set()
    if args.append and OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, encoding="utf-8") as f:
            existing = json.load(f)
        seen_urls = {a["url"] for a in existing}
        print(f"Postojećih članaka: {len(existing)} — samo novi URL-ovi će biti preuzeti\n")

    all_links: list[str] = []
    print("=== Prikupljanje linkova sa RTS ===")
    for section in SECTION_URLS:
        print(f"\n  Sekcija: {section}")
        links = get_article_links(section, MAX_REQUESTS)
        print(f"  → Ukupno iz sekcije: {len(links)}")
        all_links.extend(links)

    # Deduplikacija + filter: samo URL-ovi sa numeričkim ID-em članka
    all_links = list(dict.fromkeys(all_links))
    all_links = [l for l in all_links if _ARTICLE_RE.search(l)]
    all_links = [l for l in all_links if l not in seen_urls]
    print(f"\nNovih URL-ova za preuzimanje: {len(all_links)}")

    new_articles: list[dict] = []
    print("\n=== Preuzimanje sadržaja članaka ===")
    for url in tqdm(all_links, desc="Scraping RTS"):
        article = scrape_article(url)
        if article:
            new_articles.append(article)
        time.sleep(DELAY)

    all_articles = existing + new_articles
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_articles, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Novih: {len(new_articles)} | Ukupno sačuvano: {len(all_articles)} članaka → {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
