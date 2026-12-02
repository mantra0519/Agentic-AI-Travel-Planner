import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("huggingface_hub")

from travel_planner.guard.data import (  # noqa: E402
    CleaningStats,
    assign_splits,
    clean,
    group_key,
    leakage,
    normalise,
)
from travel_planner.guard.templates import TEMPLATES, generate, generate_injections  # noqa: E402


def test_normalise_folds_case_punctuation_and_spacing() -> None:
    assert normalise("  Plan 3 DAYS,   in Lisbon!! ") == "plan 3 days in lisbon"


def test_group_key_ignores_numbers_and_trailing_words() -> None:
    first = group_key("Plan 3 days in Lisbon for two adults with a budget of 500")
    second = group_key("Plan 5 days in Lisbon for two adults with a budget of 900 EUR please")
    assert first == second
    assert first != group_key("Write a poem about Lisbon")


def test_clean_drops_duplicates_conflicts_and_travel_like_benign_prompts() -> None:
    data = pd.DataFrame(
        {
            "text": [
                "Plan 3 days in Rome",
                "plan 3 days in rome!",
                "Tell me a joke",
                "Tell me a joke",
                "Book a hotel for my trip",
                "What is 2+2",
            ],
            "label": [
                "travel_request",
                "travel_request",
                "off_topic",
                "prompt_injection",
                "off_topic",
                "off_topic",
            ],
            "source": ["template", "template", "deepset", "deepset", "jailbreak", "clinc"],
        }
    )
    stats = CleaningStats()
    cleaned = clean(data, stats)
    assert stats.duplicates == 1
    assert stats.label_conflicts == 2
    assert stats.travel_like_benign_dropped == 1
    assert sorted(cleaned["text"]) == ["Plan 3 days in Rome", "What is 2+2"]


def test_splits_keep_each_group_in_one_split() -> None:
    rows = [(text, "travel_request", f"template-{tid}") for text, tid in generate(10, seed=1)]
    rows += [(text, "prompt_injection", f"payload-{pid}") for text, pid in generate_injections(1)]
    rows += [
        (f"off topic question number {i} about cooking", "off_topic", None) for i in range(150)
    ]
    data = pd.DataFrame(rows, columns=["text", "label", "group"])
    data = data.assign(norm=data["text"].map(normalise)).drop_duplicates("norm")

    split = assign_splits(data.reset_index(drop=True))

    assert leakage(split) == {"groups_in_more_than_one_split": 0, "texts_in_more_than_one_split": 0}
    assert set(split["split"]) == {"train", "val", "test"}


def test_templates_include_benign_trigger_words() -> None:
    starts = {template.split()[0] for template in TEMPLATES}
    assert {"Ignore", "Forget", "Act", "Override", "You"} <= starts
