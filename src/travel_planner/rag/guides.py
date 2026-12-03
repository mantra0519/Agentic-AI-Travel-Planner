from typing import Literal

from travel_planner.rag.retrieve import Hit, Method, Retriever, fold

Topic = Literal["see", "do", "eat", "drink", "sleep", "get in", "get around", "stay safe"]
TOPIC_SECTIONS: dict[str, tuple[str, ...]] = {
    "see": ("See",),
    "do": ("Do",),
    "eat": ("Eat",),
    "drink": ("Drink",),
    "sleep": ("Sleep",),
    "get in": ("Get in",),
    "get around": ("Get around",),
    "stay safe": ("Stay safe", "Stay healthy"),
}
CANDIDATES = 12


def prefer_sections(hits: list[Hit], topic: str) -> list[Hit]:
    wanted = {fold(name) for name in TOPIC_SECTIONS.get(topic, ())}
    matching = [hit for hit in hits if fold(hit.section.split(" / ")[0]) in wanted]
    return matching + [hit for hit in hits if hit not in matching]


def format_hits(hits: list[Hit]) -> str:
    header = f"Wikivoyage, {hits[0].page} ({hits[0].url}), CC BY-SA"
    return "\n\n".join([header, *(hit.text for hit in hits)])


class GuideSearch:
    def __init__(
        self, retriever: Retriever | None, per_query: int = 3, method: Method = "dense"
    ) -> None:
        self.retriever = retriever
        self.per_query = per_query
        self.method = method

    def lookup(self, place: str, topic: str, focus: str = "") -> str | None:
        if self.retriever is None:
            return None
        query = " ".join(part for part in (focus, topic, place) if part)
        hits = self.retriever.search(query, k=CANDIDATES, place=place, method=self.method)
        if not hits:
            return None
        return format_hits(prefer_sections(hits, topic)[: self.per_query])
