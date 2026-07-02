from __future__ import annotations

import json
import tempfile
from pathlib import Path

from b93torii.context_memory import StoryMemory, memory_path


def _report(root: Path, page: int, rows: list[tuple[str, str]]) -> Path:
    path = root / f"report-{page}.json"
    path.write_text(
        json.dumps(
            {"groups": [{"source": source, "translation": translation} for source, translation in rows]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="b93-memory-") as td:
        root = Path(td)
        memory = StoryMemory()
        for page, rows in [
            (1, [("ミカは神社に入らない", "Mika refuses to enter the shrine."), ("俺が先に行く", "Ren says he'll go first.")]),
            (2, [("扉が勝手に", "The door opens by itself."), ("ミカ", "Ren calls Mika by name.")]),
            (3, [("洞窟から声が", "Mika hears a voice from the cave.")]),
            (4, [("十年前", "The voice knows what happened ten years ago.")]),
            (5, [("来たことがある", "Ren admits he has been here before.")]),
            (8, [("後の章", "Much later, Mika leaves the village.")]),
        ]:
            memory.record_page(page, _report(root, page, rows), root / "missing.json")

        path = memory_path(root)
        memory.save(path)
        loaded = StoryMemory.load(path)
        context = loaded.build_context(
            "Mika and Ren are siblings. Keep the shrine name as Kurokami Shrine.",
            current_page=6,
            previous_page_limit=10,
        )
        assert "Mika and Ren are siblings" in context
        assert "Kurokami Shrine" in context
        assert "Page 5" in context and "Ren admits he has been here before" in context
        assert "Page 1" in context and "Mika refuses to enter the shrine" in context
        assert "Page 8" not in context and "Much later" not in context, "future pages must never leak backwards"
        assert "来たことがある -> Ren admits" in context, "source/translation pairs should preserve terminology"
        assert len(loaded.recent_pages) == 6

        # Retranslating an older page replaces that page in-place rather than making
        # it the newest continuity entry or contaminating earlier pages.
        memory.record_page(2, _report(root, 22, [("扉が開いた", "The door creaks open on its own.")]), root / "missing.json")
        older_context = memory.build_context("", current_page=2)
        assert "Page 2" not in older_context
        later_context = memory.build_context("", current_page=3)
        assert "The door creaks open on its own" in later_context
        assert "The door opens by itself" not in later_context
    print("page-indexed story-memory continuity tests: PASS")


if __name__ == "__main__":
    main()
