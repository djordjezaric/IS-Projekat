"""
train.py
--------
Treniranje modela OD NULE na tripletima.

Arhitektura: mali BERT (4 sloja, 256 dimenzija) sa nasumičnim težinama.
Tokenizer: multilingual BERT rječnik (samo pravila tokenizacije, bez težina).

Pokretanje (iz korijena projekta):
    uv run python src/train.py
"""

import json
import math
from pathlib import Path

from datasets import Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer
from sentence_transformers import SentenceTransformer, models
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.training_args import SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer
from sentence_transformers.sentence_transformer.evaluation import TripletEvaluator

ROOT = Path(__file__).resolve().parent.parent

TRIPLETS_PATH  = ROOT / "data" / "processed" / "triplets.json"
TEST_PATH      = ROOT / "data" / "processed" / "test_triplets.json"
CHECKPOINT_DIR = ROOT / "models" / "checkpoint"
SCRATCH_DIR    = ROOT / "models" / "scratch_init"

# Samo tokenizer rječnik (pravila tokenizacije, bez težina modela)
TOKENIZER_NAME = "bert-base-multilingual-cased"

# Arhitektura od nule — svi parametri su nasumično inicijalizovani
HIDDEN_SIZE   = 256
NUM_LAYERS    = 4
NUM_HEADS     = 4   # mora dijeliti HIDDEN_SIZE bez ostatka: 256 / 4 = 64 ✓
INTERMEDIATE  = 512
MAX_SEQ_LEN   = 256

EPOCHS     = 3
BATCH_SIZE = 16


def build_model_from_scratch() -> SentenceTransformer:
    """Kreira sentence transformer sa nasumičnim težinama (bez ikakvog pre-treniranja)."""
    print(f"Preuzimanje tokenizera: {TOKENIZER_NAME}  (samo rječnik/pravila, bez težina)")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    # from_config() inicijalizuje sve težine nasumično — nema pre-treniranja
    config = AutoConfig.from_pretrained(TOKENIZER_NAME)
    config.hidden_size         = HIDDEN_SIZE
    config.num_hidden_layers   = NUM_LAYERS
    config.num_attention_heads = NUM_HEADS
    config.intermediate_size   = INTERMEDIATE

    print(f"Arhitektura od nule: {NUM_LAYERS} sloja × {HIDDEN_SIZE} dim × {NUM_HEADS} glava")
    transformer_model = AutoModel.from_config(config)   # nasumične težine!
    n_params = sum(p.numel() for p in transformer_model.parameters())
    print(f"Ukupno parametara (nasumično inicijalizovano): {n_params:,}")

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(SCRATCH_DIR))
    transformer_model.save_pretrained(str(SCRATCH_DIR))
    word_embedding_model = models.Transformer(str(SCRATCH_DIR), max_seq_length=MAX_SEQ_LEN)

    pooling = models.Pooling(
        word_embedding_model.get_word_embedding_dimension(),
        pooling_mode_mean_tokens=True,
    )

    return SentenceTransformer(modules=[word_embedding_model, pooling])


def load_json(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("Kreiranje modela od nule (nasumične težine)...")
    model = build_model_from_scratch()

    train_data = load_json(TRIPLETS_PATH)
    test_data  = load_json(TEST_PATH)
    print(f"Train: {len(train_data)} tripleta | Test: {len(test_data)} tripleta")

    train_dataset = Dataset.from_list([
        {"anchor": t["query"], "positive": t["positive"], "negative": t["negative"]}
        for t in train_data
    ])

    loss = MultipleNegativesRankingLoss(model)
    print("Loss: MultipleNegativesRankingLoss")

    evaluator = TripletEvaluator(
        anchors   = [t["query"]    for t in test_data],
        positives = [t["positive"] for t in test_data],
        negatives = [t["negative"] for t in test_data],
        name      = "test",
    )

    steps_per_epoch = math.ceil(len(train_dataset) / BATCH_SIZE)
    warmup_steps    = math.ceil(steps_per_epoch * EPOCHS * 0.1)

    args = SentenceTransformerTrainingArguments(
        output_dir                  = str(CHECKPOINT_DIR),
        num_train_epochs            = EPOCHS,
        per_device_train_batch_size = BATCH_SIZE,
        warmup_steps                = warmup_steps,
        save_strategy               = "epoch",
        eval_strategy               = "epoch",
        logging_steps               = steps_per_epoch,
        load_best_model_at_end      = True,
        metric_for_best_model       = "eval_test_cosine_accuracy",
        greater_is_better           = True,
    )

    print(f"Epohe: {EPOCHS} | Batch: {BATCH_SIZE} | Warmup: {warmup_steps}")

    trainer = SentenceTransformerTrainer(
        model         = model,
        args          = args,
        train_dataset = train_dataset,
        loss          = loss,
        evaluator     = evaluator,
    )

    trainer.train()
    model.save_pretrained(str(CHECKPOINT_DIR))
    print(f"\n✓ Model sačuvan u {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
