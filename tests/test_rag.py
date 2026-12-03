import numpy as np
import pandas as pd

from travel_planner.agents.state import Evidence
from travel_planner.domain.itinerary import SourceKind
from travel_planner.rag.guides import GuideSearch, prefer_sections
from travel_planner.rag.ingest import ChunkStats, chunk_page, split_long
from travel_planner.rag.retrieve import Hit, Retriever, reciprocal_rank_fusion

LISBON = {
    "title": "Lisbon",
    "url": "https://en.wikivoyage.org/wiki/Lisbon",
    "text": (
        "Lisbon is the capital of Portugal and a city of hills and trams.\n\n"
        "== Eat ==\n=== Budget ===\n" + "Tasca do Chico serves cheap grilled sardines. " * 5 + "\n"
        "== Sleep ==\n=== Budget ===\n"
        + "Lisbon Destination Hostel sits inside Rossio station. " * 4
        + "\n== Connect ==\nFree wifi is common in cafes and the public library network."
    ),
}


def test_chunks_keep_parent_sections_and_unique_ids() -> None:
    stats = ChunkStats()
    rows = chunk_page(LISBON, stats)
    sections = [row["section"] for row in rows]
    assert sections == ["Eat / Budget", "Sleep / Budget"]
    assert len({row["chunk_id"] for row in rows}) == len(rows)
    assert stats.dropped_sections["Connect"] == 1
    assert stats.short_chunks_dropped == 1
    assert rows[0]["text"].startswith("Lisbon - Eat / Budget\n")


def test_long_sections_split_on_paragraphs_under_the_limit() -> None:
    text = "\n".join(["a" * 500, "b" * 500, "c" * 500])
    pieces = split_long(text, limit=1200)
    assert [len(piece) for piece in pieces] == [1001, 500]


def test_reciprocal_rank_fusion_rewards_agreement() -> None:
    assert reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=3) == [1, 3, 2]


def tiny_retriever() -> Retriever:
    chunks = pd.DataFrame(
        {
            "chunk_id": ["l-eat", "l-sleep", "p-eat"],
            "page": ["Lisbon", "Lisbon", "Porto"],
            "section": ["Eat / Budget", "Sleep / Budget", "Eat"],
            "url": ["https://en.wikivoyage.org/wiki/Lisbon"] * 2
            + ["https://en.wikivoyage.org/wiki/Porto"],
            "text": [
                "Lisbon - Eat\nTasca do Chico grilled sardines cheap dinner",
                "Lisbon - Sleep\nDestination Hostel in Rossio station",
                "Porto - Eat\nfrancesinha sandwich and sardines by the river",
            ],
        }
    )
    retriever = Retriever(chunks, np.eye(3, dtype=np.float32))
    retriever.dense_scores = lambda query: np.array([0.1, 0.2, 0.9])
    return retriever


def test_destination_filter_restricts_results_to_that_page() -> None:
    retriever = tiny_retriever()
    ids = retriever.search_ids("sardines dinner", k=3, place="lisbon")
    assert set(retriever.chunks.loc[ids, "page"]) == {"Lisbon"}
    assert retriever.search_ids("sardines", k=3, place="Atlantis") == []


def test_bm25_ranks_the_matching_chunk_first() -> None:
    retriever = tiny_retriever()
    ids = retriever.search_ids("hostel near Rossio station", k=1, method="bm25")
    assert retriever.chunks.loc[ids[0], "chunk_id"] == "l-sleep"


def test_guide_lookup_prefers_the_requested_section_and_cites_the_url() -> None:
    text = GuideSearch(tiny_retriever(), per_query=1).lookup("Lisbon", "sleep")
    assert text.startswith("Wikivoyage, Lisbon (https://en.wikivoyage.org/wiki/Lisbon), CC BY-SA")
    assert "Destination Hostel" in text


def test_prefer_sections_matches_on_the_top_level_section() -> None:
    hits = [
        Hit("a", "Lisbon", "See", "u", "t"),
        Hit("b", "Lisbon", "Eat / Budget", "u", "t"),
    ]
    assert [hit.chunk_id for hit in prefer_sections(hits, "eat")] == ["b", "a"]


def test_missing_index_returns_nothing_so_tools_fall_back_to_web() -> None:
    assert GuideSearch(None).lookup("Lisbon", "eat") is None


def test_guide_evidence_becomes_a_wikivoyage_source() -> None:
    evidence = Evidence(
        id="S1",
        agent="researcher",
        tool="search_guides",
        query="Lisbon, eat",
        text="Wikivoyage, Lisbon (https://en.wikivoyage.org/wiki/Lisbon), CC BY-SA\nLisbon - Eat",
    )
    source = evidence.to_source()
    assert source.kind == SourceKind.GUIDE
    assert source.url == "https://en.wikivoyage.org/wiki/Lisbon"


def test_guide_search_can_run_on_bm25_without_the_embedder() -> None:
    retriever = tiny_retriever()
    retriever.dense_scores = lambda query: (_ for _ in ()).throw(AssertionError("dense used"))
    text = GuideSearch(retriever, per_query=1, method="bm25").lookup("Lisbon", "sleep", "hostel")
    assert "Destination Hostel" in text
