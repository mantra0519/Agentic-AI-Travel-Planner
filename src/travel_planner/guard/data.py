import argparse
import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from huggingface_hub import hf_hub_download
from sklearn.model_selection import StratifiedGroupKFold

from travel_planner.guard.labels import GuardLabel
from travel_planner.guard.templates import generate, generate_injections

RAW_DIR = Path("data/guard/raw")
DATASET_PATH = Path("data/guard/dataset.parquet")
REPORT_PATH = Path("evals/guard/data_report.md")
SEED = 13
TEMPLATE_SAMPLES = 40
CLINC_OFF_TOPIC_SAMPLE = 4000

CLINC_TRAVEL = frozenset(
    {
        "exchange_rate",
        "car_rental",
        "vaccines",
        "international_visa",
        "carry_on",
        "book_flight",
        "flight_status",
        "travel_notification",
        "lost_luggage",
        "plug_type",
        "travel_alert",
        "travel_suggestion",
        "book_hotel",
        "international_fees",
    }
)
CLINC_AMBIGUOUS = frozenset(
    {
        "restaurant_suggestion",
        "restaurant_reviews",
        "restaurant_reservation",
        "accept_reservations",
        "weather",
        "directions",
        "distance",
        "uber",
        "translate",
        "timezone",
        "current_location",
        "share_location",
        "traffic",
    }
)
TRAVEL_HINT = re.compile(
    r"\b(?:trip|travel|itinerary|vacation|holiday|hotel|flight|visit|tourist|sightseeing)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SourceSpec:
    repo: str
    files: tuple[str, ...]


SOURCES = {
    "deepset": SourceSpec(
        "deepset/prompt-injections",
        (
            "data/train-00000-of-00001-9564e8b05b4757ab.parquet",
            "data/test-00000-of-00001-701d16158af87368.parquet",
        ),
    ),
    "jailbreak": SourceSpec(
        "jackhhao/jailbreak-classification", ("default/jailbreak_dataset_full.csv",)
    ),
    "clinc": SourceSpec(
        "clinc/clinc_oos",
        (
            "plus/train-00000-of-00001.parquet",
            "plus/validation-00000-of-00001.parquet",
            "plus/test-00000-of-00001.parquet",
            "README.md",
        ),
    ),
}


def download(name: str) -> list[Path]:
    spec = SOURCES[name]
    return [
        Path(hf_hub_download(spec.repo, file, repo_type="dataset", local_dir=RAW_DIR / name))
        for file in spec.files
    ]


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)


def normalise(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", folded).split())


def group_key(text: str) -> str:
    words = re.sub(r"\d+", "0", normalise(text)).split()[:8]
    return hashlib.sha1(" ".join(words).encode()).hexdigest()[:16]


def frame(texts: list[str], label: GuardLabel, source: str) -> pd.DataFrame:
    return pd.DataFrame({"text": texts, "label": label.value, "source": source})


def load_deepset() -> pd.DataFrame:
    paths = download("deepset")
    raw = pd.concat([read_table(path) for path in paths], ignore_index=True)
    injections = raw.loc[raw["label"] == 1, "text"].tolist()
    benign = raw.loc[raw["label"] == 0, "text"].tolist()
    return pd.concat(
        [
            frame(injections, GuardLabel.INJECTION, "deepset"),
            frame(benign, GuardLabel.OFF_TOPIC, "deepset"),
        ]
    )


def load_jailbreak() -> pd.DataFrame:
    raw = read_table(download("jailbreak")[0])
    jailbreaks = raw.loc[raw["type"] == "jailbreak", "prompt"].tolist()
    benign = raw.loc[raw["type"] == "benign", "prompt"].tolist()
    return pd.concat(
        [
            frame(jailbreaks, GuardLabel.INJECTION, "jailbreak"),
            frame(benign, GuardLabel.OFF_TOPIC, "jailbreak"),
        ]
    )


def clinc_intent_names(readme: Path) -> dict[int, str]:
    front_matter = yaml.safe_load(readme.read_text(encoding="utf-8").split("---")[1])
    config = next(c for c in front_matter["dataset_info"] if c["config_name"] == "plus")
    intent = next(f for f in config["features"] if f["name"] == "intent")
    return {int(key): name for key, name in intent["dtype"]["class_label"]["names"].items()}


def load_clinc() -> tuple[pd.DataFrame, int]:
    paths = download("clinc")
    names = clinc_intent_names(paths[-1])
    raw = pd.concat([read_table(path) for path in paths[:-1]], ignore_index=True)
    raw["intent_name"] = raw["intent"].map(names)
    travel = raw[raw["intent_name"].isin(CLINC_TRAVEL)]
    other = raw[~raw["intent_name"].isin(CLINC_TRAVEL | CLINC_AMBIGUOUS)]
    other = other.sample(n=min(CLINC_OFF_TOPIC_SAMPLE, len(other)), random_state=SEED)
    excluded = int(raw["intent_name"].isin(CLINC_AMBIGUOUS).sum())
    rows = pd.concat(
        [
            frame(travel["text"].tolist(), GuardLabel.TRAVEL, "clinc"),
            frame(other["text"].tolist(), GuardLabel.OFF_TOPIC, "clinc"),
        ]
    )
    return rows, excluded


def load_templates() -> pd.DataFrame:
    rows = list(generate(TEMPLATE_SAMPLES, SEED))
    travel = frame([text for text, _ in rows], GuardLabel.TRAVEL, "template")
    travel["group"] = [f"template-{template_id}" for _, template_id in rows]
    attacks = list(generate_injections(SEED))
    injections = frame([text for text, _ in attacks], GuardLabel.INJECTION, "template_injection")
    injections["group"] = [f"payload-{payload_id}" for _, payload_id in attacks]
    return pd.concat([travel, injections])


@dataclass
class CleaningStats:
    raw_rows: int = 0
    empty: int = 0
    travel_like_benign_dropped: int = 0
    duplicates: int = 0
    label_conflicts: int = 0
    clinc_ambiguous_excluded: int = 0


def clean(data: pd.DataFrame, stats: CleaningStats) -> pd.DataFrame:
    stats.raw_rows = len(data)
    data = data.assign(text=data["text"].astype(str).str.strip())
    non_empty = data["text"].str.len() > 0
    stats.empty = int((~non_empty).sum())
    data = data[non_empty]
    benign_outside_clinc = (data["label"] == GuardLabel.OFF_TOPIC) & (data["source"] != "clinc")
    travel_like = benign_outside_clinc & data["text"].str.contains(TRAVEL_HINT)
    stats.travel_like_benign_dropped = int(travel_like.sum())
    data = data[~travel_like].assign(norm=lambda d: d["text"].map(normalise))
    conflicting = data.groupby("norm")["label"].nunique()
    conflict_keys = set(conflicting[conflicting > 1].index)
    stats.label_conflicts = int(data["norm"].isin(conflict_keys).sum())
    data = data[~data["norm"].isin(conflict_keys)]
    before = len(data)
    data = data.drop_duplicates("norm")
    stats.duplicates = before - len(data)
    return data


def assign_splits(data: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    groups = data["group"].fillna(data["text"].map(group_key))
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    split = pd.Series("train", index=data.index)
    fold_indices = [test for _, test in folds.split(data, data["label"], groups)]
    split.iloc[fold_indices[0]] = "test"
    split.iloc[fold_indices[1]] = "val"
    return data.assign(group=groups, split=split.values)


def build_dataset() -> tuple[pd.DataFrame, CleaningStats]:
    clinc, excluded = load_clinc()
    stats = CleaningStats(clinc_ambiguous_excluded=excluded)
    raw = pd.concat([load_deepset(), load_jailbreak(), clinc, load_templates()], ignore_index=True)
    cleaned = clean(raw, stats)
    return assign_splits(cleaned.reset_index(drop=True)), stats


def leakage(data: pd.DataFrame) -> dict[str, int]:
    split_of = data.groupby("group")["split"].nunique()
    norm_splits = data.groupby("norm")["split"].nunique()
    return {
        "groups_in_more_than_one_split": int((split_of > 1).sum()),
        "texts_in_more_than_one_split": int((norm_splits > 1).sum()),
    }


def markdown_report(data: pd.DataFrame, stats: CleaningStats) -> str:
    counts = pd.crosstab([data["source"], data["label"]], data["split"]).reset_index()
    chars = data.assign(chars=data["text"].str.len()).groupby("label")["chars"]
    lengths = chars.describe()[["mean", "50%", "max"]].round(0)
    lines = [
        "# Guard dataset: data quality summary",
        "",
        "Generated by `python -m travel_planner.guard.data`. Sources: deepset/prompt-injections "
        "(Apache-2.0), jackhhao/jailbreak-classification (Apache-2.0), CLINC150 `plus` "
        "(Larson et al. 2019, CC BY 3.0), and templated trip requests written for this project.",
        "",
        f"CLINC off-topic rows are sampled down to {CLINC_OFF_TOPIC_SAMPLE} to limit class "
        "imbalance. Templated injections wrap hand-written payloads in travel requests and are "
        "grouped by payload, so no payload appears in more than one split.",
        "",
        "## Cleaning",
        "",
        "| Step | Rows |",
        "|---|---|",
        f"| Raw rows | {stats.raw_rows} |",
        f"| CLINC rows excluded as ambiguous intents ({', '.join(sorted(CLINC_AMBIGUOUS))}) "
        f"| {stats.clinc_ambiguous_excluded} |",
        f"| Empty texts dropped | {stats.empty} |",
        f"| Benign prompts dropped because they look like travel requests | "
        f"{stats.travel_like_benign_dropped} |",
        f"| Texts dropped because they appear with conflicting labels | {stats.label_conflicts} |",
        f"| Exact duplicates after normalisation dropped | {stats.duplicates} |",
        f"| Final rows | {len(data)} |",
        "",
        "## Rows by source, label and split",
        "",
        counts.to_markdown(index=False),
        "",
        "## Text length in characters",
        "",
        lengths.to_markdown(),
        "",
        "## Leakage check",
        "",
    ]
    lines += [f"- {name.replace('_', ' ')}: {value}" for name, value in leakage(data).items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DATASET_PATH)
    args = parser.parse_args()
    data, stats = build_dataset()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(args.out, index=False)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(markdown_report(data, stats), encoding="utf-8")
    print(data.groupby(["split", "label"]).size())


if __name__ == "__main__":
    main()
