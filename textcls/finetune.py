"""Fine-tune a BERT-family encoder for TREC coarse classification with HF Transformers."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .data import LABELS, ROOT

LABEL2ID = {label: i for i, label in enumerate(LABELS)}


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def finetune(model_name: str, train: pd.DataFrame, test: pd.DataFrame, epochs: int = 3,
             batch_size: int = 32, lr: float = 5e-5, max_length: int = 64, seed: int = 42):
    """Train on 90% of ``train``, keep the epoch with the best accuracy on the other 10%,
    then predict ``test``. Returns (test predictions, Trainer, seconds)."""
    set_seed(seed)
    start = time.time()
    fit, dev = train_test_split(train, test_size=0.1, stratify=train.label, random_state=seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def to_dataset(df: pd.DataFrame) -> Dataset:
        ds = Dataset.from_dict({"text": df.text.tolist(), "label": df.label.map(LABEL2ID).tolist()})
        return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=max_length),
                      batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID)
    args = TrainingArguments(
        output_dir=str(ROOT / "outputs" / model_name.replace("/", "_")),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=128,
        learning_rate=lr,
        warmup_steps=int(0.1 * epochs * np.ceil(len(fit) / batch_size)),
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_strategy="epoch",
        report_to="none",
        seed=seed,
        disable_tqdm=True,
        dataloader_pin_memory=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=to_dataset(fit),
        eval_dataset=to_dataset(dev),
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda p: {"accuracy": float((p.predictions.argmax(-1) == p.label_ids).mean())},
    )
    trainer.train()
    logits = trainer.predict(to_dataset(test)).predictions
    y_pred = [LABELS[i] for i in np.argmax(logits, axis=-1)]
    return y_pred, trainer, time.time() - start
