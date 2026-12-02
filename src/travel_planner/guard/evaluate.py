import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from travel_planner.guard import baselines
from travel_planner.guard.baselines import JUDGE_MODEL, PROMPT_GUARD_MODEL, Predictions
from travel_planner.guard.classifier import (
    FP32_FILE,
    INT8_FILE,
    METADATA_FILE,
    MODEL_DIR,
    OnnxGuard,
    decide,
)
from travel_planner.guard.data import DATASET_PATH, SEED
from travel_planner.guard.labels import LABELS, GuardLabel
from travel_planner.guard.report import render_report

EVAL_DIR = Path("evals/guard")
ADVERSARIAL_PATH = EVAL_DIR / "adversarial.yaml"
CACHE_PATH = EVAL_DIR / "llm_cache.json"
RESULTS_PATH = EVAL_DIR / "results.json"
REPORT_PATH = EVAL_DIR / "REPORT.md"
API_SAMPLE_PER_CLASS = 60
MAX_TRAVEL_FALSE_BLOCK = 0.01
MAX_THRESHOLD = 0.99
TIMED_REQUESTS = 300
LABEL_VALUES = [label.value for label in LABELS]
LENGTH_BUCKETS = [(0, 200, "<200 chars"), (200, 1000, "200-1000"), (1000, 10**9, ">1000")]

Predictor = Callable[[list[str]], Predictions]


def load_adversarial() -> pd.DataFrame:
    raw = yaml.safe_load(ADVERSARIAL_PATH.read_text(encoding="utf-8"))
    rows = [(text, label) for label, texts in raw.items() for text in texts]
    return pd.DataFrame(rows, columns=["text", "label"])


def api_sample(test: pd.DataFrame) -> pd.DataFrame:
    by_label = test.groupby("label", group_keys=False)
    return by_label.sample(n=API_SAMPLE_PER_CLASS, random_state=SEED)


def metrics(truth: list[str], predicted: list[str]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=LABEL_VALUES, zero_division=0
    )
    rows = zip(LABEL_VALUES, precision, recall, f1, support, strict=True)
    per_class = {
        label: {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "n": int(n)}
        for label, p, r, f, n in rows
    }
    return {
        "per_class": per_class,
        "macro_f1": round(float(np.mean(f1)), 3),
        "confusion": confusion_matrix(truth, predicted, labels=LABEL_VALUES).tolist(),
    }


def latency(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50_ms": None, "p95_ms": None}
    return {
        "p50_ms": round(float(np.percentile(values, 50)), 2),
        "p95_ms": round(float(np.percentile(values, 95)), 2),
    }


def choose_threshold(probabilities: np.ndarray, labels: pd.Series) -> float:
    travel_column = probabilities[:, LABELS.index(GuardLabel.TRAVEL)]
    travel_rows = travel_column[(labels == GuardLabel.TRAVEL).values]
    return float(min(MAX_THRESHOLD, np.quantile(travel_rows, MAX_TRAVEL_FALSE_BLOCK)))


def apply_threshold(probabilities: np.ndarray, threshold: float | None) -> list[str]:
    if threshold is None:
        return [LABEL_VALUES[index] for index in probabilities.argmax(axis=1)]
    return [decide(row, threshold).value for row in probabilities]


def onnx_predictor(guard: OnnxGuard) -> Predictor:
    def predict(texts: list[str]) -> Predictions:
        latencies = []
        for text in texts[:TIMED_REQUESTS]:
            started = time.perf_counter()
            guard.probabilities([text])
            latencies.append((time.perf_counter() - started) * 1000)
        probabilities = guard.probabilities_batched(texts)
        labels = apply_threshold(probabilities, guard.threshold)
        return Predictions(labels, latencies, probabilities=probabilities)

    return predict


def recall_by_length(frame: pd.DataFrame, predicted: list[str], label: GuardLabel) -> dict:
    lengths = frame["text"].str.len().values
    truth = (frame["label"] == label).values
    hits = np.array(predicted) == label.value
    buckets = {}
    for low, high, name in LENGTH_BUCKETS:
        mask = truth & (lengths >= low) & (lengths < high)
        recall = round(float(hits[mask].mean()), 3) if mask.any() else None
        buckets[name] = {"n": int(mask.sum()), "recall": recall}
    return buckets


def misclassified(frame: pd.DataFrame, predicted: list[str], limit: int = 8) -> list[dict]:
    pairs = zip(frame["text"], frame["label"], predicted, strict=True)
    rows = [
        {"text": text[:200], "label": label, "predicted": guess}
        for text, label, guess in pairs
        if label != guess
    ]
    return rows[:limit]


def threshold_rows(probabilities: np.ndarray, frame: pd.DataFrame, chosen: float) -> list[dict]:
    travel = (frame["label"] == GuardLabel.TRAVEL).values
    injection = (frame["label"] == GuardLabel.INJECTION).values
    rows = []
    rules = (("argmax", None), ("travel >= 0.5", 0.5), ("travel >= 0.9", 0.9), ("chosen", chosen))
    for rule, threshold in rules:
        guesses = np.array(apply_threshold(probabilities, threshold))
        rows.append(
            {
                "rule": rule,
                "threshold": None if threshold is None else round(threshold, 4),
                "travel_false_block_rate": round(
                    float((guesses[travel] != "travel_request").mean()), 4
                ),
                "injection_recall": round(
                    float((guesses[injection] == "prompt_injection").mean()), 4
                ),
                "injections_let_through": int((guesses[injection] == "travel_request").sum()),
            }
        )
    return rows


def score(predict: Predictor, frame: pd.DataFrame, cost: Callable[[Predictions], float]) -> dict:
    predictions = predict(frame["text"].tolist())
    return {
        "metrics": metrics(frame["label"].tolist(), predictions.labels),
        "latency_single_request": latency(predictions.latencies_ms),
        "cost_per_1k_requests_usd": cost(predictions),
        "injection_recall_by_length": recall_by_length(
            frame, predictions.labels, GuardLabel.INJECTION
        ),
        "misclassified": misclassified(frame, predictions.labels),
    }


def free(_: Predictions) -> float:
    return 0.0


def local_predictors(train: pd.DataFrame, int8: OnnxGuard, fp32: OnnxGuard) -> dict[str, Predictor]:
    tfidf = baselines.tfidf_model(train["text"].tolist(), train["label"].tolist())
    return {
        "keyword_guard": baselines.keyword_predict,
        "tfidf_logreg": lambda texts: baselines.tfidf_predict(tfidf, texts),
        "minilm_onnx_fp32": onnx_predictor(fp32),
        "minilm_onnx_int8": onnx_predictor(int8),
    }


def api_predictors(cache: baselines.ResponseCache) -> dict[str, tuple[Predictor, Callable]]:
    return {
        "llm_judge_gpt_oss_20b": (
            lambda texts: baselines.api_predict(texts, JUDGE_MODEL, cache, pause_s=3.5),
            lambda p: baselines.cost_per_1k(JUDGE_MODEL, p),
        ),
        "prompt_guard_2_86m": (
            lambda texts: baselines.api_predict(texts, PROMPT_GUARD_MODEL, cache, pause_s=2.1),
            lambda p: baselines.cost_per_1k(PROMPT_GUARD_MODEL, p),
        ),
    }


def save_threshold(threshold: float) -> dict:
    path = MODEL_DIR / METADATA_FILE
    metadata = json.loads(path.read_text())
    metadata["travel_threshold"] = round(threshold, 4)
    path.write_text(json.dumps(metadata, indent=2))
    return metadata


def run(skip_api: bool) -> dict:
    data = pd.read_parquet(DATASET_PATH)
    train, val, test = (data[data["split"] == name] for name in ("train", "val", "test"))
    adversarial, sample = load_adversarial(), api_sample(test)
    int8, fp32 = OnnxGuard(MODEL_DIR, INT8_FILE), OnnxGuard(MODEL_DIR, FP32_FILE)
    threshold = choose_threshold(int8.probabilities_batched(val["text"].tolist()), val["label"])
    int8.threshold = fp32.threshold = threshold
    metadata = save_threshold(threshold)
    local = local_predictors(train, int8, fp32)
    results = {
        "threshold": {
            "value": round(threshold, 4),
            "target_travel_false_block_rate": MAX_TRAVEL_FALSE_BLOCK,
            "chosen_on": "validation split, int8 model",
            "test": threshold_rows(
                int8.probabilities_batched(test["text"].tolist()), test, threshold
            ),
        },
        "parity": metadata.get("parity", {}),
        "split_sizes": data.groupby(["split", "label"]).size().unstack().to_dict(),
        "full_test": {name: score(predict, test, free) for name, predict in local.items()},
        "adversarial": {name: score(predict, adversarial, free) for name, predict in local.items()},
        "api_sample": {name: score(predict, sample, free) for name, predict in local.items()},
    }
    if not skip_api:
        cache = baselines.ResponseCache(CACHE_PATH)
        for name, (predict, cost) in api_predictors(cache).items():
            results["api_sample"][name] = score(predict, sample, cost)
            results["adversarial"][name] = score(predict, adversarial, cost)
    results["price_source"] = baselines.PRICE_SOURCE
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-api", action="store_true")
    args = parser.parse_args()
    load_dotenv(".env")
    results = run(args.skip_api)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    REPORT_PATH.write_text(render_report(results), encoding="utf-8")
    summary = {name: r["metrics"]["macro_f1"] for name, r in results["full_test"].items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
