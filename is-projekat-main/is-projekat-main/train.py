"""
train.py
--------
Fine-tuning modela na tripletima.

Pokretanje:
    uv run python train.py
"""

import json
import math
from pathlib import Path

from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.training_args import SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer
from sentence_transformers.sentence_transformer.evaluation import TripletEvaluator

TRIPLETS_PATH  = Path("data/triplets.json")
TEST_PATH      = Path("data/test_triplets.json")
CHECKPOINT_DIR = Path("models/checkpoint")

BASE_MODEL = "distiluse-base-multilingual-cased-v1"
EPOCHS     = 3
BATCH_SIZE = 16


def load_json(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Učitavanje modela: {BASE_MODEL}")
    model = SentenceTransformer(BASE_MODEL)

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