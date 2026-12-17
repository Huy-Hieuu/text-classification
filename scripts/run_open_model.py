"""Run an open LLM on the TREC test set (zero-shot + few-shot) on a CUDA GPU.

Predictions are cached in results/predictions/open_<model>_{zero,few}-shot.json and the
scores in results/metrics/. Afterwards 03_open_model.ipynb re-runs from the cache on any machine.

    python scripts/run_open_model.py --model Qwen/Qwen2.5-0.5B-Instruct
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from textcls.data import few_shot_examples, load_trec  # noqa: E402
from textcls.llm import run_open_model  # noqa: E402
from textcls.metrics import evaluate  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="Hugging Face model id")
parser.add_argument("--batch-size", type=int, default=32)
args = parser.parse_args()

train, test = load_trec()
results = run_open_model(args.model, test.text.tolist(), few_shot_examples(train), args.batch_size)
for method, (y_pred, meta) in results.items():
    evaluate(method, "3-open-model", test.label, y_pred, meta["seconds"],
             notes=f"{meta['model']} {method.rsplit('_', 1)[1]} trên {meta['device']}")
