"""TREC question classification data (coarse, 6 classes).

The raw files come from the original TREC QC release (Li & Roth, 2002):
5,452 training questions and the official 500-question test set (TREC 10).
Files are downloaded once into ``data/trec/`` (git-ignored).
"""

from __future__ import annotations

import random
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "trec"
RESULTS_DIR = ROOT / "results"

BASE_URL = "https://cogcomp.seas.upenn.edu/Data/QA/QC/"
FILES = {"train": "train_5500.label", "test": "TREC_10.label"}

LABELS = ["ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"]

LABEL_DESCRIPTIONS = {
    "ABBR": "abbreviation: asks for the expansion or the short form of something (e.g. 'What does NASA stand for?')",
    "DESC": "description: asks for a definition, description, manner or reason (what is X, how, why)",
    "ENTY": "entity: asks for a thing such as an animal, color, food, product, event, language, sport, substance, term, word",
    "HUM": "human: asks for a person, a group or organization of people, or a person's title or description",
    "LOC": "location: asks for a place such as a city, country, state, mountain, river or other location",
    "NUM": "numeric: asks for a number such as a date, count, distance, money, percentage, size, speed, temperature, period",
}


def download(force: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        path = DATA_DIR / name
        if force or not path.exists():
            urllib.request.urlretrieve(BASE_URL + name, path)


def _read(path: Path) -> pd.DataFrame:
    rows = []
    # The raw files are latin-1 and contain one stray 0xF0 byte.
    for line in path.read_bytes().replace(b"\xf0", b" ").decode("latin-1").splitlines():
        line = line.strip()
        if not line:
            continue
        fine, text = line.split(" ", 1)
        coarse, _ = fine.split(":", 1)
        rows.append({"text": text.strip(), "label": coarse, "fine_label": fine})
    return pd.DataFrame(rows)


def load_trec() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(train, test)`` DataFrames with columns text, label, fine_label."""
    download()
    train = _read(DATA_DIR / FILES["train"])
    test = _read(DATA_DIR / FILES["test"])
    assert len(train) == 5452 and len(test) == 500, (len(train), len(test))
    return train, test


def few_shot_examples(train: pd.DataFrame, per_class: int = 3, seed: int = 42) -> list[dict]:
    """A fixed, seeded set of demonstrations taken from the training set only."""
    rng = random.Random(seed)
    examples = []
    for label in LABELS:
        texts = train.loc[train.label == label, "text"].tolist()
        examples += [{"text": t, "label": label} for t in rng.sample(texts, per_class)]
    rng.shuffle(examples)
    return examples
