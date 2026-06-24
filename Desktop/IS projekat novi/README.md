# Semantička pretraga vijesti — mini-BERT treniran od nule

Projekat za semantičku pretragu srpskih vijesti sa RTS-a (Radio-televizija Srbije).
Model je treniran **od nule** — bez ikakvih unaprijed naučenih težina — isključivo na
scraped RTS podacima, korištenjem Sentence Transformers frameworka.

---

## Struktura projekta

```
IS projekat novi/
├── src/
│   ├── data_preparation.py   # Scraping, čišćenje i gradnja tripleta
│   ├── train.py              # Treniranje mini-BERT modela od nule
│   ├── evaluate.py           # Evaluacija (MRR, Recall@K)
│   └── predict.py            # Interaktivna semantička pretraga
├── data/
│   ├── raw/                  # Sirovi scraped članci (nije u git-u)
│   └── processed/            # Korpus i tripleti (nije u git-u)
├── models/
│   ├── checkpoint/           # Istrenirani model (nije u git-u)
│   └── scratch_init/         # Inicijalne nasumične težine (nije u git-u)
├── results/
│   └── metrics/
│       └── metrics.json      # Rezultati evaluacije
├── docs/
│   └── dokumentacija.pdf     # Projektna dokumentacija
├── pyproject.toml
└── requirements.txt
```

---

## Instalacija

Preporučujemo `uv`:

```bash
pip install uv
uv sync
```

Alternativno, klasičan pip:

```bash
pip install -r requirements.txt
```

> **Napomena:** Zbog buga u `sentence-transformers 5.6.0` na Pythonu 3.14,
> `scipy` i `sklearn` moraju biti importovani prije `sentence_transformers`
> (već riješeno u evaluate.py i predict.py).

---

## Pokretanje — korak po korak

### 1. Priprema podataka (scraping + čišćenje + tripleti)

```bash
uv run python src/data_preparation.py
```

Ako već imaš `data/raw/raw_articles.json`, preskoči scraping:

```bash
uv run python src/data_preparation.py --skip-scrape
```

Koraci koji se izvršavaju:
- Scraping 18 sekcija RTS sajta
- Čišćenje HTML-a, deduplikacija, filtriranje kratkih tekstova
- Gradnja tripleta sa BM25 hard-negative strategijom (90/10 train/test split)

### 2. Treniranje modela

```bash
uv run python src/train.py
```

Trenira mini-BERT arhitekturu (4 sloja, 256 dim) sa **nasumičnim težinama** na
train tripletima. Istrenirani model se čuva u `models/checkpoint/`.

### 3. Evaluacija

```bash
uv run python src/evaluate.py
```

Računa MRR, Recall@1, Recall@5 i Recall@10 na test skupu.
Rezultati se čuvaju u `results/metrics/metrics.json`.

### 4. Interaktivna pretraga

```bash
uv run python src/predict.py
```

Primjer:
```
Upit> poplava Srbija
Upit> Novak Djokovic tenis
Upit> q
```

---

## Model

| Parametar             | Vrijednost                          |
|-----------------------|-------------------------------------|
| Arhitektura           | BERT (Transformer encoder)          |
| Broj slojeva          | 4                                   |
| Dimenzija             | 256                                 |
| Attention heads       | 4                                   |
| Inicijalizacija       | Nasumična (treniran od nule)        |
| Tokenizer             | bert-base-multilingual-cased        |
| Framework             | sentence-transformers 5.6.0         |

---

## Dataset

| Parametar             | Vrijednost                          |
|-----------------------|-------------------------------------|
| Izvor                 | RTS (Radio-televizija Srbije)       |
| Broj sekcija          | 18 (vijesti + sport)                |
| Ukupno članaka        | 6.055                               |
| Train tripleta        | 5.450                               |
| Test tripleta         | 605                                 |
| Negativi              | BM25 hard-negative                  |
| Train/test split      | 90% / 10%                           |

---

## Rezultati

| Metrika    | Vrijednost |
|------------|------------|
| MRR        | 0.4888     |
| Recall@1   | 0.4198     |
| Recall@5   | 0.5636     |
| Recall@10  | 0.6165     |

Detalji u `results/metrics/metrics.json`.
