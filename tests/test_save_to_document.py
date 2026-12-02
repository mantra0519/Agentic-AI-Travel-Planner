from datetime import datetime
from pathlib import Path

from travel_planner.api.export import render_plan, save_document


def test_render_plan_has_no_indented_lines_or_attribution() -> None:
    rendered = render_plan("Day 1: Alfama", datetime(2026, 12, 2, 9, 30))

    assert rendered.startswith("# Travel plan\n")
    assert "Generated: 2026-12-02 09:30" in rendered
    assert "Day 1: Alfama" in rendered
    assert "Atriyo" not in rendered
    assert not any(line.startswith("    ") for line in rendered.splitlines())


def test_save_document_writes_file_and_returns_path(tmp_path: Path) -> None:
    saved = save_document("Day 1: Alfama", directory=tmp_path)

    assert saved is not None
    assert Path(saved).parent == tmp_path
    assert "Day 1: Alfama" in Path(saved).read_text(encoding="utf-8")


def test_save_document_returns_none_when_directory_is_a_file(tmp_path: Path) -> None:
    blocker = tmp_path / "output"
    blocker.write_text("not a directory", encoding="utf-8")

    assert save_document("plan", directory=blocker) is None
