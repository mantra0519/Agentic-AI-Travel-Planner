from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

MAX_LENGTH = 128
HEAD_TOKENS = 64


@dataclass(frozen=True)
class Batch:
    input_ids: np.ndarray
    attention_mask: np.ndarray
    token_type_ids: np.ndarray


class GuardTokenizer:
    def __init__(self, tokenizer: Tokenizer, max_length: int = MAX_LENGTH) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.cls_id = tokenizer.token_to_id("[CLS]")
        self.sep_id = tokenizer.token_to_id("[SEP]")
        self.pad_id = tokenizer.token_to_id("[PAD]")

    @classmethod
    def from_file(cls, path: Path, max_length: int = MAX_LENGTH) -> "GuardTokenizer":
        return cls(Tokenizer.from_file(str(path)), max_length)

    def head_and_tail(self, ids: list[int]) -> list[int]:
        budget = self.max_length - 2
        if len(ids) <= budget:
            return ids
        head = min(HEAD_TOKENS, budget)
        return ids[:head] + ids[len(ids) - (budget - head) :]

    def encode_ids(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        return [self.cls_id, *self.head_and_tail(ids), self.sep_id]

    def batch(self, texts: Sequence[str]) -> Batch:
        encoded = [self.encode_ids(text) for text in texts]
        width = max(len(ids) for ids in encoded)
        input_ids = np.full((len(encoded), width), self.pad_id, dtype=np.int64)
        attention = np.zeros((len(encoded), width), dtype=np.int64)
        for row, ids in enumerate(encoded):
            input_ids[row, : len(ids)] = ids
            attention[row, : len(ids)] = 1
        return Batch(input_ids, attention, np.zeros_like(input_ids))
