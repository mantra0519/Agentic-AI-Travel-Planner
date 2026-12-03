import argparse
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pandas as pd

from travel_planner.rag.destinations import DESTINATIONS

API_URL = "https://en.wikivoyage.org/w/api.php"
USER_AGENT = "travel-planner-portfolio/0.1 (educational project)"
RAW_PATH = Path("data/rag/raw_pages.jsonl")
CHUNKS_PATH = Path("data/rag/chunks.parquet")
REPORT_PATH = Path("evals/rag/data_report.md")
MAX_CHARS = 1200
MIN_CHARS = 120
DROPPED_SECTIONS = frozenset({"Connect", "Go next", "Cope", "Learn", "Work"})
SECTION = re.compile(r"^(={2,4})\s*(.+?)\s*\1\s*$", re.MULTILINE)
BOILERPLATE = re.compile(
    r"^.*(is a (usable|guide|outline|star) (article|city|region)|travel guide to .* is|"
    r"This (city|region|district) travel guide).*$",
    re.IGNORECASE | re.MULTILINE,
)


def get_with_backoff(client: httpx.Client, params: dict, attempts: int = 6) -> httpx.Response:
    for attempt in range(attempts):
        response = client.get(API_URL, params=params)
        if response.status_code != 429:
            response.raise_for_status()
            return response
        time.sleep(float(response.headers.get("retry-after", 5 * 2**attempt)))
    response.raise_for_status()
    return response


def fetch_page(client: httpx.Client, title: str) -> dict | None:
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts|info",
        "inprop": "url",
        "explaintext": 1,
        "exsectionformat": "wiki",
        "redirects": 1,
        "titles": title,
    }
    page = next(iter(get_with_backoff(client, params).json()["query"]["pages"].values()))
    if "missing" in page or not page.get("extract"):
        return None
    return {"query": title, "title": page["title"], "url": page["fullurl"], "text": page["extract"]}


def load_pages(path: Path = RAW_PATH) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def download(titles: tuple[str, ...], path: Path = RAW_PATH, pause_s: float = 1.5) -> list[dict]:
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {page["query"] for page in load_pages(path)}
    missing = []
    with (
        httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30) as client,
        path.open("a", encoding="utf-8") as out,
    ):
        for title in (t for t in titles if t not in done):
            page = fetch_page(client, title)
            if page is None:
                missing.append(title)
            else:
                out.write(json.dumps(page) + "\n")
                out.flush()
            time.sleep(pause_s)
    if missing:
        print(f"missing pages: {missing}")
    return load_pages(path)


def sections(text: str) -> list[tuple[str, str, str]]:
    parts = SECTION.split(text)
    found = [("Introduction", "Introduction", parts[0])]
    top = "Introduction"
    for index in range(1, len(parts) - 2, 3):
        level, heading, body = len(parts[index]), parts[index + 1], parts[index + 2]
        top = heading if level == 2 else top
        path = heading if level == 2 else f"{top} / {heading}"
        found.append((path, top, body))
    return found


def split_long(text: str, limit: int = MAX_CHARS) -> list[str]:
    pieces, current = [], ""
    for paragraph in (p.strip() for p in text.split("\n") if p.strip()):
        if current and len(current) + len(paragraph) + 1 > limit:
            pieces.append(current)
            current = ""
        current = (
            f"{current}\n{paragraph}".strip() if len(paragraph) <= limit else paragraph[:limit]
        )
    if current:
        pieces.append(current)
    return pieces


@dataclass
class ChunkStats:
    pages: int = 0
    sections_seen: int = 0
    dropped_sections: Counter = field(default_factory=Counter)
    boilerplate_lines: int = 0
    short_chunks_dropped: int = 0


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")


def chunk_page(page: dict, stats: ChunkStats) -> list[dict]:
    rows = []
    for heading, top, body in sections(page["text"]):
        stats.sections_seen += 1
        if top in DROPPED_SECTIONS:
            stats.dropped_sections[top] += 1
            continue
        stats.boilerplate_lines += len(BOILERPLATE.findall(body))
        cleaned = BOILERPLATE.sub("", body).strip()
        for number, text in enumerate(split_long(cleaned)):
            if len(text) < MIN_CHARS:
                stats.short_chunks_dropped += 1
                continue
            rows.append(
                {
                    "chunk_id": f"wv:{slug(page['title'])}#{slug(heading)}:{number}",
                    "page": page["title"],
                    "section": heading,
                    "url": page["url"],
                    "text": f"{page['title']} - {heading}\n{text}",
                    "chars": len(text),
                }
            )
    return rows


def build_chunks(pages: list[dict]) -> tuple[pd.DataFrame, ChunkStats]:
    stats = ChunkStats(pages=len(pages))
    rows = [row for page in pages for row in chunk_page(page, stats)]
    chunks = pd.DataFrame(rows).drop_duplicates("chunk_id").reset_index(drop=True)
    return chunks, stats


def report(chunks: pd.DataFrame, stats: ChunkStats, requested: int) -> str:
    lengths = chunks["chars"].describe(percentiles=[0.5, 0.9]).round(0)
    top_sections = chunks["section"].value_counts().head(12)
    lines = [
        "# Wikivoyage corpus: data quality summary",
        "",
        "Text from [Wikivoyage](https://en.wikivoyage.org), CC BY-SA 4.0. Fetched with the "
        "MediaWiki API as plain-text extracts and chunked by section with a "
        f"{MAX_CHARS}-character limit. Generated by `python -m travel_planner.rag.ingest`.",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Destinations requested | {requested} |",
        f"| Pages fetched | {stats.pages} |",
        f"| Sections seen | {stats.sections_seen} |",
        f"| Sections dropped ({', '.join(sorted(DROPPED_SECTIONS))}) | "
        f"{sum(stats.dropped_sections.values())} |",
        f"| Boilerplate status lines removed | {stats.boilerplate_lines} |",
        f"| Chunks under {MIN_CHARS} characters dropped | {stats.short_chunks_dropped} |",
        f"| Chunks kept | {len(chunks)} |",
        f"| Chunk length mean / median / p90 / max | {lengths['mean']:.0f} / {lengths['50%']:.0f}"
        f" / {lengths['90%']:.0f} / {lengths['max']:.0f} |",
        "",
        "Most common sections:",
        "",
        "| Section | Chunks |",
        "|---|---|",
        *[f"| {name} | {count} |" for name, count in top_sections.items()],
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="download pages again")
    args = parser.parse_args()
    if args.refresh:
        RAW_PATH.unlink(missing_ok=True)
    pages = download(DESTINATIONS)
    chunks, stats = build_chunks(pages)
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    chunks.to_parquet(CHUNKS_PATH, index=False)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report(chunks, stats, len(DESTINATIONS)), encoding="utf-8")
    print(f"{len(chunks)} chunks from {stats.pages} pages")


if __name__ == "__main__":
    main()
