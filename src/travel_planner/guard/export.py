import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification

from travel_planner.guard.classifier import FP32_FILE, INT8_FILE, METADATA_FILE, MODEL_DIR
from travel_planner.guard.data import DATASET_PATH
from travel_planner.guard.labels import LABELS
from travel_planner.guard.tokenize import MAX_LENGTH, GuardTokenizer
from travel_planner.guard.train import OUTPUT_DIR

INPUT_NAMES = ["input_ids", "attention_mask", "token_type_ids"]


def export_onnx(torch_dir: Path, out_path: Path) -> None:
    model = AutoModelForSequenceClassification.from_pretrained(torch_dir).eval()
    model.config.return_dict = False
    sample = GuardTokenizer.from_file(torch_dir / "tokenizer.json").batch(["Plan 3 days in Rome"])
    inputs = tuple(torch.from_numpy(getattr(sample, name)) for name in INPUT_NAMES)
    dynamic = {name: {0: "batch", 1: "sequence"} for name in INPUT_NAMES}
    torch.onnx.export(
        model,
        inputs,
        out_path,
        input_names=INPUT_NAMES,
        output_names=["logits"],
        dynamic_axes={**dynamic, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def onnx_logits(
    session: ort.InferenceSession, tokenizer: GuardTokenizer, texts: list[str]
) -> np.ndarray:
    outputs = []
    for start in range(0, len(texts), 64):
        batch = tokenizer.batch(texts[start : start + 64])
        feed = {name: getattr(batch, name) for name in INPUT_NAMES}
        outputs.append(session.run(["logits"], feed)[0])
    return np.concatenate(outputs)


@torch.no_grad()
def torch_logits(torch_dir: Path, tokenizer: GuardTokenizer, texts: list[str]) -> np.ndarray:
    model = AutoModelForSequenceClassification.from_pretrained(torch_dir).eval()
    outputs = []
    for start in range(0, len(texts), 64):
        batch = tokenizer.batch(texts[start : start + 64])
        feed = {name: torch.from_numpy(getattr(batch, name)) for name in INPUT_NAMES}
        outputs.append(model(**feed).logits.numpy())
    return np.concatenate(outputs)


def parity(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    return {
        "max_abs_logit_diff": float(np.abs(reference - candidate).max()),
        "argmax_agreement": float((reference.argmax(1) == candidate.argmax(1)).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--out", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fp32, int8 = args.out / FP32_FILE, args.out / INT8_FILE
    export_onnx(args.torch_dir, fp32)
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, per_channel=True)
    shutil.copy(args.torch_dir / "tokenizer.json", args.out / "tokenizer.json")

    texts = pd.read_parquet(DATASET_PATH).query("split == 'test'")["text"].tolist()
    tokenizer = GuardTokenizer.from_file(args.torch_dir / "tokenizer.json")
    reference = torch_logits(args.torch_dir, tokenizer, texts)
    report = {
        name: parity(reference, onnx_logits(ort.InferenceSession(str(path)), tokenizer, texts))
        for name, path in (("onnx_fp32", fp32), ("onnx_int8", int8))
    }
    report["sizes_mb"] = {p.name: round(p.stat().st_size / 1e6, 1) for p in (fp32, int8)}
    metadata_path = args.out / METADATA_FILE
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    metadata.update(
        {"labels": [label.value for label in LABELS], "max_length": MAX_LENGTH, "parity": report}
    )
    metadata.setdefault("travel_threshold", 0.5)
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
