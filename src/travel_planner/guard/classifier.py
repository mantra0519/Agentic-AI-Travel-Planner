import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from pydantic import BaseModel

from travel_planner.guard.keywords import contains_prompt_injection
from travel_planner.guard.labels import LABELS, GuardLabel
from travel_planner.guard.tokenize import GuardTokenizer

MODEL_DIR = Path("models/guard")
FP32_FILE = "model.onnx"
INT8_FILE = "model.int8.onnx"
METADATA_FILE = "guard.json"


class GuardDecision(BaseModel):
    label: GuardLabel
    blocked: bool
    travel_probability: float
    source: str


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


def decide(probabilities: np.ndarray, threshold: float) -> GuardLabel:
    travel = LABELS.index(GuardLabel.TRAVEL)
    if probabilities[travel] >= threshold:
        return GuardLabel.TRAVEL
    others = [index for index in range(len(LABELS)) if index != travel]
    return LABELS[max(others, key=lambda index: probabilities[index])]


class OnnxGuard:
    def __init__(self, model_dir: Path = MODEL_DIR, model_file: str = INT8_FILE) -> None:
        metadata = json.loads((model_dir / METADATA_FILE).read_text())
        self.threshold = float(metadata["travel_threshold"])
        self.tokenizer = GuardTokenizer.from_file(
            model_dir / "tokenizer.json", metadata["max_length"]
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / model_file), options, providers=["CPUExecutionProvider"]
        )

    def probabilities(self, texts: list[str]) -> np.ndarray:
        batch = self.tokenizer.batch(texts)
        feed = {
            "input_ids": batch.input_ids,
            "attention_mask": batch.attention_mask,
            "token_type_ids": batch.token_type_ids,
        }
        return softmax(self.session.run(["logits"], feed)[0])

    def probabilities_batched(self, texts: list[str], size: int = 64) -> np.ndarray:
        chunks = [self.probabilities(texts[i : i + size]) for i in range(0, len(texts), size)]
        return np.concatenate(chunks)

    def classify(self, text: str) -> GuardDecision:
        probabilities = self.probabilities([text])[0]
        label = decide(probabilities, self.threshold)
        travel = float(probabilities[LABELS.index(GuardLabel.TRAVEL)])
        return GuardDecision(
            label=label,
            blocked=label != GuardLabel.TRAVEL,
            travel_probability=travel,
            source="onnx",
        )


class KeywordGuard:
    def classify(self, text: str) -> GuardDecision:
        injection = contains_prompt_injection(text)
        return GuardDecision(
            label=GuardLabel.INJECTION if injection else GuardLabel.TRAVEL,
            blocked=injection,
            travel_probability=0.0 if injection else 1.0,
            source="keywords",
        )


def load_guard(model_dir: Path = MODEL_DIR) -> OnnxGuard | KeywordGuard:
    if (model_dir / INT8_FILE).exists() and (model_dir / METADATA_FILE).exists():
        return OnnxGuard(model_dir)
    return KeywordGuard()
