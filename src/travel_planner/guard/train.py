import argparse
import json
import random
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sklearn.metrics import f1_score
from torch import nn
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from travel_planner.guard.data import DATASET_PATH
from travel_planner.guard.labels import LABEL_INDEX, LABELS
from travel_planner.guard.tokenize import GuardTokenizer

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OUTPUT_DIR = Path("models/guard/torch")
TRACKING_URI = "sqlite:///mlruns/mlflow.db"
EXPERIMENT = "guard-classifier"


@dataclass(frozen=True)
class TrainConfig:
    base_model: str = BASE_MODEL
    epochs: int = 4
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    patience: int = 1
    seed: int = 13
    max_length: int = 128


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tensors(tokenizer: GuardTokenizer, texts: list[str]) -> dict[str, torch.Tensor]:
    batch = tokenizer.batch(texts)
    return {
        "input_ids": torch.from_numpy(batch.input_ids),
        "attention_mask": torch.from_numpy(batch.attention_mask),
        "token_type_ids": torch.from_numpy(batch.token_type_ids),
    }


def batches(frame: pd.DataFrame, size: int, shuffle: bool, seed: int) -> Iterator[pd.DataFrame]:
    order = frame.sample(frac=1, random_state=seed) if shuffle else frame
    for start in range(0, len(order), size):
        yield order.iloc[start : start + size]


def class_weights(labels: pd.Series) -> torch.Tensor:
    counts = labels.map(LABEL_INDEX).value_counts().reindex(range(len(LABELS)), fill_value=0)
    weights = len(labels) / (len(LABELS) * counts.clip(lower=1))
    return torch.tensor(weights.values, dtype=torch.float32)


@torch.no_grad()
def predict_proba(
    model: nn.Module, tokenizer: GuardTokenizer, texts: list[str], batch_size: int = 64
) -> np.ndarray:
    model.eval()
    outputs = []
    for start in range(0, len(texts), batch_size):
        logits = model(**tensors(tokenizer, texts[start : start + batch_size])).logits
        outputs.append(torch.softmax(logits, dim=-1).numpy())
    return np.concatenate(outputs)


def macro_f1(model: nn.Module, tokenizer: GuardTokenizer, frame: pd.DataFrame) -> float:
    predictions = predict_proba(model, tokenizer, frame["text"].tolist()).argmax(axis=1)
    return float(f1_score(frame["label"].map(LABEL_INDEX), predictions, average="macro"))


def train_epoch(
    model: nn.Module,
    tokenizer: GuardTokenizer,
    train: pd.DataFrame,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: TrainConfig,
    epoch: int,
) -> float:
    model.train()
    losses = []
    for chunk in batches(train, config.batch_size, shuffle=True, seed=config.seed + epoch):
        logits = model(**tensors(tokenizer, chunk["text"].tolist())).logits
        loss = loss_fn(logits, torch.tensor(chunk["label"].map(LABEL_INDEX).values))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        losses.append(loss.item())
    return float(np.mean(losses))


def load_model(config: TrainConfig) -> nn.Module:
    return AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label.value: index for index, label in enumerate(LABELS)},
    )


def fit(config: TrainConfig, data: pd.DataFrame, output_dir: Path) -> dict[str, float]:
    set_seed(config.seed)
    tokenizer_path = Path(hf_hub_download(config.base_model, "tokenizer.json"))
    tokenizer = GuardTokenizer.from_file(tokenizer_path, config.max_length)
    train, val = data[data["split"] == "train"], data[data["split"] == "val"]
    model = load_model(config)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train["label"]))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    steps = config.epochs * -(-len(train) // config.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * config.warmup_ratio), steps)
    best, stale, history = -1.0, 0, {}
    for epoch in range(config.epochs):
        started = time.perf_counter()
        loss = train_epoch(model, tokenizer, train, loss_fn, optimizer, scheduler, config, epoch)
        score = macro_f1(model, tokenizer, val)
        history = {"train_loss": loss, "val_macro_f1": score}
        mlflow.log_metrics({**history, "epoch_seconds": time.perf_counter() - started}, step=epoch)
        print(f"epoch {epoch}: loss={loss:.4f} val_macro_f1={score:.4f}")
        if score > best:
            best, stale = score, 0
            model.save_pretrained(output_dir)
            (output_dir / "tokenizer.json").write_bytes(tokenizer_path.read_bytes())
        else:
            stale += 1
            if stale > config.patience:
                break
    return {"best_val_macro_f1": best, **history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--data", type=Path, default=DATASET_PATH)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    config = TrainConfig(epochs=args.epochs)
    data = pd.read_parquet(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params({**asdict(config), "train_rows": int((data["split"] == "train").sum())})
        result = fit(config, data, args.out)
        mlflow.log_metrics({"best_val_macro_f1": result["best_val_macro_f1"]})
    (args.out / "train_config.json").write_text(json.dumps(asdict(config), indent=2))
    print(result)


if __name__ == "__main__":
    main()
