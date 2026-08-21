# News Semantic Search — Fine-tuned Embedding Model

Projekat za semantičko pretraživanje srpskih vesti. Fine-tuning malog multilingual modela
na automatski generisanom datasetu tripleta iz scrape-ovanih vesti.

---

## Struktura projekta

```
news-semantic-search/
├── scraper.py            # Preuzimanje vesti sa N1 Info
├── clean.py              # Čišćenje i deduplikacija
├── build_triplets.py     # Generisanje tripleta (dataset)
├── train.py              # Fine-tuning sentence-transformers modela
├── evaluate.py           # Metrike + analiza grešaka
├── search.py             # Interaktivno pretraživanje (demo)
├── pyproject.toml        # Zavisnosti (uv)
├── data/
│   ├── raw_articles.json     # Sirovi skrejpovani tekstovi
│   ├── corpus.json           # Očišćeni tekstovi
│   ├── triplets.json         # Train tripleti
│   └── test_triplets.json    # Test tripleti
├── models/
│   └── checkpoint/           # Fine-tuned model (HuggingFace format)
└── results/
    └── metrics.json          # Rezultati evaluacije
```

---

## Instalacija

Preporučujemo `uv` (brži od pip-a):

```bash
# Instalacija uv (ako nije instaliran)
pip install uv

# Kreiranje virtuelnog okruženja i instalacija zavisnosti
uv sync
```

Alternativno, klasičan pip:

```bash
pip install -r requirements.txt
# ili direktno iz pyproject.toml
pip install sentence-transformers torch requests beautifulsoup4 tqdm rank-bm25 scikit-learn
```

---

## Pokretanje — korak po korak

### 1. Scraping vesti

```bash
python scraper.py
```

Preuzima vesti sa N1 Info (vesti, ekonomija, svet, sport).
Čuva u `data/raw_articles.json` (~1000–3000 vesti).

### 2. Čišćenje korpusa

```bash
python clean.py
# Opcionalno — bez dijakritike:
python clean.py --no-diacritics
```

Uklanja HTML, normalizuje tekst, filtrira kratke tekstove, deduplikuje.
Čuva u `data/corpus.json`.

### 3. Generisanje dataseta (tripleti)

```bash
python build_triplets.py
```

Za svaki članak generiše:
- **upit** = naslov članka
- **pozitivan** = tekst istog članka
- **negativan** = BM25 hard-negative (najsličniji drugi članak)

Čuva u `data/triplets.json` (train) i `data/test_triplets.json` (test, 10%).

### 4. Trening modela

```bash
python train.py
# Opcije:
python train.py --loss triplet --epochs 5 --batch-size 32
```

Fine-tuning `paraphrase-multilingual-MiniLM-L12-v2` sa MultipleNegativesRankingLoss.
Checkpoint se čuva u `models/checkpoint/`.

### 5. Evaluacija

```bash
python evaluate.py
```

Računa Recall@1, Recall@5, Recall@10 i MRR na test skupu.
Poredi bazni model vs fine-tuned model i ispisuje top greške.

### 6. Interaktivna pretraga (demo)

```bash
python search.py
# Opcije:
python search.py --model base    # koristi bazni model
python search.py --top-k 10     # vrati Top-10 rezultata
```

Primer sesije:
```
Upit> izbori Srbija
#1  [0.9231]  Opozicija bojkotuje parlamentarne izbore
#2  [0.8874]  RIK odbio žalbe opozicionih stranaka
...
```

---

## Dataset

| Parametar             | Vrednost              |
|-----------------------|-----------------------|
| Izvor                 | N1 Info (n1info.rs)   |
| Broj sirovih vesti    | ~1000–3000            |
| Broj čistih vesti     | ~800–2500             |
| Broj train tripleta   | ~300–500              |
| Strategija negativa   | BM25 hard-negative    |
| Train/test split      | 90% / 10%             |

---

## Rezultati

Primer rezultata (popuniti posle treninga):

| Metrika    | Bazni model | Fine-tuned |
|------------|-------------|------------|
| Recall@1   | —           | —          |
| Recall@5   | —           | —          |
| Recall@10  | —           | —          |
| MRR        | —           | —          |

Detalji u `results/metrics.json`.

---

## Model

Bazni model: [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)

- 12 slojeva, 118M parametara
- Podržava 50+ jezika uključujući srpski
- Dimenzija embeddings: 384
